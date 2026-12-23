# src/aie_estimator/generation/rag/estimator.py
"""
5-stage grounded RAG estimation service: reformulate -> retrieve -> context assembly -> generate -> validate.

Turns a raw client transcript into an hours-based ``Estimate`` grounded in retrieved
historical budget chunks. Emits correlated stage-level observability across all five
stages, supports optional retry-safe idempotency caching, returns ``confidence="insufficient"``
right away without calling the LLM when no chunks qualify or fit in the input limit, and
checks that every cited ``chunk_id`` is real and all fields agree (with at most one retry).
"""

# --- Python Standard Library ---
from typing import Any, Final

# --- Third Party Libraries ---
from pydantic import ValidationError
import structlog

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.llm import GenerationOptions, call_llm
from aie_estimator.foundation.prompts.loader import render_rag_estimation_prompt
from aie_estimator.generation.rag.context_assembler import build_context_block
from aie_estimator.generation.rag.idempotency import IdempotencyStore, hash_transcript
from aie_estimator.generation.rag.observability import get_current_request_id, log_stage
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.generation.rag.validation import (
    check_coherence,
    verify_citations,
)
from aie_estimator.schemas.query_reformulation import EstimationQuery
from aie_estimator.schemas.rag_estimation import CitationReport, Estimate, RagEstimationResult
from aie_estimator.schemas.search import DEFAULT_SEARCH_K, SearchMode
from aie_estimator.settings import (
    DEFAULT_RAG_INPUT_CONTEXT_MAX_TOKENS,
    DEFAULT_RAG_OUTPUT_GENERATION_MAX_TOKENS,
)
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()


class RagGenerationError(Exception):
    """Raised when the LLM call fails or the estimate still has contradictory fields (coherence errors) after retry."""


def _insufficient_estimate(explanation: str) -> Estimate:
    """
    Build an ``Estimate`` with ``confidence="insufficient"`` when no LLM call is needed.

    :param explanation: Plain-language reason explaining why estimation was skipped.

    :return: Consistent ``Estimate`` with ``confidence="insufficient"`` and null totals.
    """
    return Estimate(
        total_estimated_hours=None,
        duration_weeks=None,
        modules=[],
        sources=[],
        assumptions=[],
        confidence="insufficient",
        reasoning=explanation,
        insufficient_context_explanation=explanation,
    )


def _build_correction_feedback(
    *,
    citation_report: CitationReport,
    coherent: bool,
    estimate: Estimate,
    valid_ids: list[int],
) -> str:
    """
    Describe invented citations and field contradictions for the single retry prompt.

    :param citation_report: Citation audit result identifying any dangling ``chunk_id`` values.
    :param coherent: Whether the initial ``Estimate`` passed internal consistency (matching confidence, hours sum, and required fields).
    :param estimate: Initial ``Estimate`` returned by the LLM.
    :param valid_ids: Sorted list of valid ``chunk_id`` values present in ``<sources>``.

    :return: Concise corrective instruction string for ``<correction>``.
    """
    parts: list[str] = []
    if citation_report.dangling_citations:
        parts.append(
            f"Remove invalid chunk_id values {citation_report.dangling_citations}. "
            f"Every SourceReference must copy an exact integer chunk_id and matching integer document_id from the same <source> tag in <sources> ({valid_ids}) "
            "with a verbatim evidence quote, or mark unsupported tasks with grounded=false, estimated_hours=null, and sources=[]."
        )
    if not coherent:
        if estimate.confidence == "insufficient":
            parts.append(
                "When confidence is 'insufficient', set total_estimated_hours=null, "
                "duration_weeks=null, modules=[], sources=[], and provide a non-empty insufficient_context_explanation."
            )
        else:
            # TaskItem guarantees non-null estimated_hours appears only on grounded tasks.
            grounded_sum = sum(
                task.estimated_hours
                for module in estimate.modules
                for task in module.tasks
                if task.estimated_hours is not None
            )
            parts.append(
                f"Ensure modules is non-empty with at least one grounded=true task, duration_weeks >= 1, "
                f"insufficient_context_explanation is null, and total_estimated_hours ({estimate.total_estimated_hours}) "
                f"equals the sum of grounded task estimated_hours ({grounded_sum}) and is > 0."
            )
    return " ".join(parts)


class RagEstimator:
    """Runs transcript reformulation, multi-query search, XML context building, and checked LLM estimation."""

    def __init__(
        self,
        reformulator: QueryReformulator,
        retriever: SemanticRetriever,
        *,
        model: str = DEFAULT_FAST_PROFILE,
        max_output_generation_tokens: int = DEFAULT_RAG_OUTPUT_GENERATION_MAX_TOKENS,
        max_input_context_tokens: int = DEFAULT_RAG_INPUT_CONTEXT_MAX_TOKENS,
        use_u_pattern: bool = True,
        idempotency_store: IdempotencyStore | None = None,
    ) -> None:
        """
        Initialize the grounded RAG estimator with its search/LLM helpers and token limits.

        :param reformulator: Service that turns raw client transcripts into structured search queries.
        :param retriever: Multi-query semantic/hybrid retriever.
        :param model: Logical LLM profile or concrete model identifier for generation.
        :param max_output_generation_tokens: Maximum output token limit sent to ``GenerationOptions``.
        :param max_input_context_tokens: Maximum BPE (Byte Pair Encoding) tokens allowed for assembled ``<source>`` context.
        :param use_u_pattern: If ``True``, place the best chunks at the start and end of the context (U-pattern).
        :param idempotency_store: Optional store used to cache and deduplicate idempotent estimation calls.
        """
        self._reformulator = reformulator
        self._retriever = retriever
        self._idempotency_store = idempotency_store
        self.model: Final[str] = model
        self.max_output_generation_tokens: Final[int] = max_output_generation_tokens
        self.max_input_context_tokens: Final[int] = max_input_context_tokens
        self.use_u_pattern: Final[bool] = use_u_pattern

    async def _generate(
        self,
        *,
        structured_query: EstimationQuery,
        context_block: str,
        request_id: str,
        correction_feedback: str | None = None,
    ) -> tuple[Estimate, dict[str, Any]]:
        """
        Render the estimation prompt and call the LLM to produce a structured ``Estimate``.

        :param structured_query: Distilled ``EstimationQuery`` project brief.
        :param context_block: Assembled XML ``<source>`` context string.
        :param request_id: Correlation identifier tying failure logs to the active request.
        :param correction_feedback: Optional validation feedback appended when retrying once.

        :return: Tuple of validated ``Estimate`` and raw provider response dictionary.
        :raises RagGenerationError: If the provider call fails or the response does not match the ``Estimate`` schema.
        """
        system_prompt, user_prompt = render_rag_estimation_prompt(
            structured_query=structured_query,
            context_block=context_block,
            correction_feedback=correction_feedback,
        )
        opts = GenerationOptions(model=self.model, max_tokens=self.max_output_generation_tokens)
        try:
            response = await call_llm(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                opts=opts,
                response_model=Estimate,
            )
            estimate = Estimate.model_validate(response.get("result"))
        except (LLMProviderError, ValidationError) as e:
            log.error(
                "rag_estimation_failed",
                request_id=request_id,
                error_type=type(e).__name__,
                model=self.model,
                retried=correction_feedback is not None,
            )
            raise RagGenerationError(f"Grounded estimation failed: {type(e).__name__}") from e
        return estimate, response

    async def _validate_estimate(
        self,
        *,
        estimate: Estimate,
        response: dict[str, Any],
        structured_query: EstimationQuery,
        context_block: str,
        valid_ids: set[int],
        request_id: str,
        costs: list[float | None],
    ) -> tuple[Estimate, CitationReport, bool, str]:
        """
        Verify citations and coherence on ``estimate``, retrying once on violations.

        :param estimate: Candidate ``Estimate`` from initial LLM generation.
        :param response: Provider metadata dictionary for the initial generation.
        :param structured_query: Distilled ``EstimationQuery`` used on retry.
        :param context_block: Assembled XML ``<source>`` context used on retry.
        :param valid_ids: Set of retrieved ``chunk_id`` values shown to the LLM.
        :param request_id: Correlation identifier for structured logs.
        :param costs: Mutable list collecting USD costs across initial and retry calls.

        :return: Tuple of ``(final_estimate, citation_report, retried, reported_model)``.
        :raises RagGenerationError: If coherence fails even after corrective retry.
        """
        retried = False
        with log_stage("validation", request_id, model=self.model):
            # Audit both task-line SourceReference items and top-level SourceCitation entries.
            citation_report = verify_citations(estimate, valid_ids)
            # Check for coherence violations (confirming fields and grounded task hour sums agree).
            coherent = check_coherence(estimate)
            if citation_report.dangling_citations or not coherent:
                # Allow one corrective retry with explicit feedback before accepting degraded citations or failing.
                retried = True
                feedback = _build_correction_feedback(
                    citation_report=citation_report,
                    coherent=coherent,
                    estimate=estimate,
                    valid_ids=sorted(valid_ids),
                )
                estimate, response = await self._generate(
                    structured_query=structured_query,
                    context_block=context_block,
                    request_id=request_id,
                    correction_feedback=feedback,
                )
                costs.append(response.get("cost_usd"))
                citation_report = verify_citations(estimate, valid_ids)
                coherent = check_coherence(estimate)

            reported_model = str(response.get("model") or self.model)
            log.info(
                "rag_citations_verified",
                request_id=request_id,
                total_lines=citation_report.total_lines,
                grounded_lines=citation_report.grounded_lines,
                dangling_lines=citation_report.dangling_lines,
                insufficient_lines=citation_report.insufficient_lines,
                verified_citations=citation_report.verified_citations,
                dangling_citations=citation_report.dangling_citations,
                retried=retried,
            )
            if not coherent:
                log.error(
                    "rag_estimation_failed",
                    request_id=request_id,
                    error_type="coherence_violation",
                    model=reported_model,
                    retried=retried,
                )
                raise RagGenerationError("Estimate violates confidence or hour-sum coherence rules.")

            if citation_report.dangling_citations:
                # Keep unrepaired dangling citations visible instead of stripping them; coherent
                # estimates with cited chunks cannot have confidence="insufficient".
                log.warning(
                    "rag_citations_dangling_detected",
                    request_id=request_id,
                    dangling_citations=citation_report.dangling_citations,
                    dangling_lines=citation_report.dangling_lines,
                )
                estimate = estimate.model_copy(update={"confidence": "low"})

        return estimate, citation_report, retried, reported_model

    async def _cache_idempotent_estimate(
        self,
        *,
        key: str | None,
        transcript_hash: str | None,
        estimate: Estimate,
    ) -> None:
        """
        Store an ``Estimate`` in ``idempotency_store`` when both key and store are active.

        :param key: Normalized idempotency key, or ``None`` if idempotency is disabled for this call.
        :param transcript_hash: Precomputed SHA-256 transcript digest.
        :param estimate: Grounded or insufficient ``Estimate`` to cache.
        """
        if key and self._idempotency_store is not None and transcript_hash is not None:
            await self._idempotency_store.set(key, transcript_hash, estimate)

    async def estimate_from_transcript_with_details(
        self,
        transcript: str,
        *,
        k: int = DEFAULT_SEARCH_K,
        mode: SearchMode = "vector",
        idempotency_key: str | None = None,
    ) -> RagEstimationResult:
        """
        Build a citation-checked ``Estimate`` along with the kept chunks and ``CitationReport``.

        Returns empty ``kept_chunks`` and ``citation_report=None`` when an idempotency cache hit,
        low-confidence retrieval, or empty assembled context skips LLM generation.

        :param transcript: Raw client meeting transcript text.
        :param k: Maximum number of chunks requested from retrieval.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param idempotency_key: Optional caller key for retry-safe response caching.

        :return: ``RagEstimationResult`` holding the estimate, kept chunks, and citation report.
        :raises ValueError: If ``transcript`` is blank or retrieval queries are invalid.
        :raises IdempotencyConflictError: If ``idempotency_key`` was already cached for a different transcript.
        :raises RagGenerationError: If the LLM call fails or fields still contradict each other (internal consistency / coherence) after retry.
        """
        request_id = get_current_request_id()
        normalized_key = idempotency_key.strip() if idempotency_key is not None else None
        transcript_hash: str | None = None

        if normalized_key and self._idempotency_store is not None:
            # Hash the transcript and check whether this idempotency key already has a cached result.
            transcript_hash = hash_transcript(transcript)
            cached_estimate = await self._idempotency_store.get(normalized_key, transcript_hash)
            if cached_estimate is not None:
                # Log only the first 12 characters of idempotency_key so retries can be traced without logging full caller tokens.
                log.info(
                    "rag_idempotency_hit",
                    request_id=request_id,
                    key_prefix=normalized_key[:12],
                    confidence=cached_estimate.confidence,
                )
                return RagEstimationResult(estimate=cached_estimate, kept_chunks=[], citation_report=None)

        with log_stage("reformulation", request_id, mode=mode, k=k):
            reformulation = await self._reformulator.reformulate(transcript)

        with log_stage(
            "retrieval",
            request_id,
            mode=mode,
            k=k,
            sub_query_count=len(reformulation.sub_queries),
        ):
            retrieval = await self._retriever.search_by_queries(
                reformulation.sub_queries,
                k=k,
                mode=mode,
                filters=reformulation.filters,
                document_types=["historical_budget"],
            )

        if retrieval.low_confidence:
            log.info(
                "rag_estimation_short_circuited",
                request_id=request_id,
                reason="low_confidence",
                mode=mode,
                sub_query_count=len(reformulation.sub_queries),
            )
            insufficient = _insufficient_estimate(
                "No historical budgets crossed the relevance threshold for this project."
            )
            # Cache short-circuited insufficient estimates too so retries return the same answer without re-running retrieval.
            await self._cache_idempotent_estimate(
                key=normalized_key,
                transcript_hash=transcript_hash,
                estimate=insufficient,
            )
            return RagEstimationResult(estimate=insufficient, kept_chunks=[], citation_report=None)

        with log_stage("context_assembly", request_id, candidate_count=len(retrieval.results)):
            assembled = build_context_block(
                retrieval.results,
                max_input_context_tokens=self.max_input_context_tokens,
                use_u_pattern=self.use_u_pattern,
            )

        if not assembled.kept_chunks:
            log.info(
                "rag_estimation_short_circuited",
                request_id=request_id,
                reason="empty_context",
                mode=mode,
                dropped_chunks=assembled.dropped_count,
            )
            insufficient = _insufficient_estimate(
                "Retrieved historical budgets exceeded the context token budget."
            )
            # Cache empty-context insufficient estimates so retries stay deterministic without re-querying.
            await self._cache_idempotent_estimate(
                key=normalized_key,
                transcript_hash=transcript_hash,
                estimate=insufficient,
            )
            return RagEstimationResult(estimate=insufficient, kept_chunks=[], citation_report=None)

        with log_stage(
            "generation",
            request_id,
            model=self.model,
            kept_chunks=len(assembled.kept_chunks),
            context_tokens=assembled.token_count,
        ):
            estimate, response = await self._generate(
                structured_query=reformulation.query,
                context_block=assembled.context_block,
                request_id=request_id,
            )

        costs: list[float | None] = [response.get("cost_usd")]
        valid_ids = {chunk.chunk_id for chunk in assembled.kept_chunks}
        estimate, citation_report, retried, reported_model = await self._validate_estimate(
            estimate=estimate,
            response=response,
            structured_query=reformulation.query,
            context_block=assembled.context_block,
            valid_ids=valid_ids,
            request_id=request_id,
            costs=costs,
        )

        present_costs = [c for c in costs if c is not None]
        total_cost = sum(present_costs) if present_costs else None
        log.info(
            "rag_estimation_completed",
            request_id=request_id,
            confidence=estimate.confidence,
            kept_chunks=len(assembled.kept_chunks),
            dropped_chunks=assembled.dropped_count,
            context_tokens=assembled.token_count,
            retried=retried,
            dangling_citations_count=len(citation_report.dangling_citations),
            model=reported_model,
            cost_usd=total_cost,
        )
        await self._cache_idempotent_estimate(
            key=normalized_key,
            transcript_hash=transcript_hash,
            estimate=estimate,
        )
        return RagEstimationResult(
            estimate=estimate,
            kept_chunks=assembled.kept_chunks,
            citation_report=citation_report,
        )

    async def estimate_from_transcript(
        self,
        transcript: str,
        *,
        k: int = DEFAULT_SEARCH_K,
        mode: SearchMode = "vector",
        idempotency_key: str | None = None,
    ) -> Estimate:
        """
        Build a citation-checked, hours-based ``Estimate`` from a raw client transcript.

        :param transcript: Raw client meeting transcript text.
        :param k: Maximum number of chunks requested from retrieval.
        :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
        :param idempotency_key: Optional caller key for retry-safe response caching.

        :return: Grounded and checked ``Estimate`` instance.
        :raises ValueError: If ``transcript`` is blank or retrieval queries are invalid.
        :raises IdempotencyConflictError: If ``idempotency_key`` was already cached for a different transcript.
        :raises RagGenerationError: If the LLM call fails or fields still contradict each other (internal consistency / coherence) after retry.
        """
        result = await self.estimate_from_transcript_with_details(
            transcript,
            k=k,
            mode=mode,
            idempotency_key=idempotency_key,
        )
        return result.estimate
