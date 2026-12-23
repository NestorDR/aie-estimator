# scripts/verify_citations_s11.py
"""
Reproducible proof CLI for line-level RAG citation verification (``verify_citations``).

Runs an offline controlled proof by default—evaluating an ``Estimate`` with two
grounded lines, one ``grounded=False`` abstention line, and one intentionally planted
dangling citation (``chunk_id=999``)—to verify detection and print a formatted
``CitationReport`` table without requiring database or LLM access. Pass ``--live`` to
execute ``RagEstimator`` end-to-end against the configured database and LLM.
"""

# --- Python Standard Library ---
import argparse
import asyncio
from pathlib import Path
import sys
from typing import Final

# --- App modules ---
from aie_estimator.generation.rag.validation import verify_citations
from aie_estimator.schemas.rag_estimation import (
    Assumption,
    CitationReport,
    Estimate,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)
from aie_estimator.settings import get_settings

_BACKEND_DIR: Final[Path] = Path(__file__).resolve().parent.parent
_DEFAULT_TRANSCRIPT: Final[Path] = _BACKEND_DIR.parent / "examples" / "transcripts" / "01_clear.txt"
_PLANTED_DANGLING_CHUNK_ID: Final[int] = 999


def _build_controlled_estimate() -> tuple[Estimate, set[int]]:
    """
    Build a deterministic ``Estimate`` containing grounded, abstained, and dangling lines.

    :return: Tuple of ``(controlled_estimate, retrieved_chunk_ids)``.
    """
    estimate = Estimate(
        total_estimated_hours=80,
        duration_weeks=3,
        modules=[
            WorkModule(
                name="Core Platform",
                tasks=[
                    TaskItem(
                        name="OAuth2 SSO setup",
                        estimated_hours=40,
                        grounded=True,
                        sources=[
                            SourceReference(
                                chunk_id=12,
                                document_id=3,
                                evidence="OAuth2 SSO setup baseline: 40h",
                            )
                        ],
                    ),
                    TaskItem(
                        name="PostgreSQL audit log",
                        estimated_hours=24,
                        grounded=True,
                        sources=[
                            SourceReference(
                                chunk_id=19,
                                document_id=5,
                                evidence="Audit log table and events: 24h",
                            )
                        ],
                    ),
                    TaskItem(
                        name="Stripe webhook sync",
                        estimated_hours=16,
                        grounded=True,
                        sources=[
                            SourceReference(
                                chunk_id=_PLANTED_DANGLING_CHUNK_ID,
                                document_id=9,
                                evidence="Fabricated Stripe webhook estimate: 16h",
                            )
                        ],
                    ),
                ],
            ),
            WorkModule(
                name="Loyalty",
                tasks=[
                    TaskItem(
                        name="Loyalty points engine",
                        estimated_hours=None,
                        grounded=False,
                        sources=[],
                    )
                ],
            ),
        ],
        sources=[
            SourceCitation(chunk_id=12, relevance="high", used_for="OAuth2 baseline"),
            SourceCitation(chunk_id=19, relevance="medium", used_for="Audit logging"),
            SourceCitation(chunk_id=_PLANTED_DANGLING_CHUNK_ID, relevance="low", used_for="Planted dangling reference"),
        ],
        assumptions=[
            Assumption(
                description="Loyalty points engine excluded from historical estimates.",
                impact="high",
                rationale="No loyalty budget chunk matched retrieval.",
            )
        ],
        confidence="low",
        reasoning="Controlled proof combining grounded, abstained, and planted dangling citations.",
        insufficient_context_explanation=None,
    )
    return estimate, {12, 19}


def _format_report(mode_label: str, estimate: Estimate, report: CitationReport) -> str:
    """
    Format a ``CitationReport`` summary and per-line audit table for terminal inspection.

    :param mode_label: Execution mode header (``"OFFLINE"`` or ``"LIVE"``).
    :param estimate: Audited ``Estimate`` instance.
    :param report: Resulting ``CitationReport`` from ``verify_citations``.

    :return: Multi-line human-readable report string.
    """
    lines = [
        f"=== Citation Verification ({mode_label}) ===",
        f"confidence={estimate.confidence} total_estimated_hours={estimate.total_estimated_hours}",
        (
            f"lines: total={report.total_lines} grounded={report.grounded_lines} "
            f"dangling={report.dangling_lines} insufficient={report.insufficient_lines}"
        ),
        f"verified_citations={report.verified_citations}",
        f"dangling_citations={report.dangling_citations}",
        "",
        f"{'MODULE':<18} {'TASK':<26} {'STATUS':<13} {'CITED':<12} {'MISSING'}",
        "-" * 82,
    ]
    for entry in report.lines:
        lines.append(
            f"{entry.module_name:<18} {entry.task_name:<26} {entry.status:<13} "
            f"{entry.cited_chunk_ids!s:<12} {entry.missing_chunk_ids}"
        )
    return "\n".join(lines)


def _run_offline() -> int:
    """
    Execute the default offline controlled proof and assert dangling citation detection.

    :return: Exit code ``0`` when the controlled report matches expected counts, ``1`` otherwise.
    """
    estimate, retrieved_ids = _build_controlled_estimate()
    report = verify_citations(estimate, retrieved_ids)
    print(_format_report("OFFLINE", estimate, report))

    if (
        report.total_lines != 4
        or report.grounded_lines != 2
        or report.dangling_lines != 1
        or report.insufficient_lines != 1
        or report.verified_citations != [12, 19]
        or report.dangling_citations != [_PLANTED_DANGLING_CHUNK_ID]
    ):
        print("Error: controlled citation verification counts did not match expected values.", file=sys.stderr)
        return 1
    return 0


async def _run_live(transcript: str) -> int:
    """
    Execute ``RagEstimator`` against the configured database and LLM and print its ``CitationReport``.

    :param transcript: Raw client transcript text to estimate.

    :return: Exit code ``0`` on success, ``1`` on missing configuration or execution failure.
    """
    # Initialize Settings before importing LiteLLM-backed modules so LITELLM_LOCAL_MODEL_COST_MAP is configured.
    settings = get_settings()
    if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
        print("Error: OPENAI_API_KEY is required for --live mode.", file=sys.stderr)
        return 1

    from openai import AsyncOpenAI

    from aie_estimator.foundation.persistence.database import close_pool, open_pool
    from aie_estimator.foundation.persistence.repositories.vector_store import VectorStoreRepository
    from aie_estimator.generation.rag.context_assembler import build_context_block
    from aie_estimator.generation.rag.embedding.embedder import OpenAIEmbedder
    from aie_estimator.generation.rag.estimator import RagEstimator
    from aie_estimator.generation.rag.query_reformulator import QueryReformulator
    from aie_estimator.generation.rag.reranker import CrossEncoderReranker
    from aie_estimator.generation.rag.retriever import SemanticRetriever
    from aie_estimator.schemas.search import (
        DEFAULT_SEARCH_K,
        SearchFilters,
        SearchMode,
        SearchResponse,
        SearchResult,
    )

    class _RecordingRetriever(SemanticRetriever):
        """Retains the latest retrieved results for post-run ``CitationReport`` auditing."""

        last_results: tuple[SearchResult, ...] = ()

        async def search_by_queries(
            self,
            queries: list[str],
            *,
            k: int = DEFAULT_SEARCH_K,
            mode: SearchMode = "vector",
            filters: SearchFilters | None = None,
            document_types: list[str] | None = None,
        ) -> SearchResponse:
            """
            Execute multi-query search and keep the returned results for citation verification.

            :param queries: Sub-queries passed to ``SemanticRetriever.search_by_queries``.
            :param k: Maximum chunks requested per search.
            :param mode: Retrieval strategy (``"vector"`` or ``"hybrid"``).
            :param filters: Optional metadata filters.
            :param document_types: Optional document type restrictions.

            :return: ``SearchResponse`` returned by ``SemanticRetriever``.
            """
            response = await super().search_by_queries(
                queries,
                k=k,
                mode=mode,
                filters=filters,
                document_types=document_types,
            )
            # Store as an immutable tuple to avoid sharing a mutable class-level list across instances.
            self.last_results = tuple(response.results)
            return response

    pool = await open_pool(settings)
    try:
        async with AsyncOpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            max_retries=0,
        ) as openai_client:
            repository = VectorStoreRepository(pool)
            embedder = OpenAIEmbedder(client=openai_client)
            reranker = CrossEncoderReranker(model_name=settings.reranker_model)
            retriever = _RecordingRetriever(
                repository=repository,
                embedder=embedder,
                reranker=reranker,
                reranker_enabled=settings.reranker_enabled,
                recall_top_k=settings.retrieval_recall_top_k,
                rrf_k=settings.retrieval_rrf_k,
                iterative_scan=settings.hnsw_iterative_scan,
                ef_search=settings.hnsw_ef_search,
                distance_threshold=settings.retrieval_distance_threshold,
                max_chunks_per_document=settings.retrieval_max_chunks_per_document,
                temporal_decay_enabled=settings.temporal_decay_enabled,
                temporal_decay_half_life_days=settings.temporal_decay_half_life_days,
            )
            reformulator = QueryReformulator(
                model=settings.query_reformulator_model,
                max_tokens=settings.query_reformulator_max_tokens,
            )
            estimator = RagEstimator(
                reformulator=reformulator,
                retriever=retriever,
                model=settings.rag_generation_model,
                max_output_generation_tokens=settings.rag_output_generation_max_tokens,
                max_input_context_tokens=settings.rag_input_context_max_tokens,
                use_u_pattern=settings.rag_context_use_u_pattern,
            )
            estimate = await estimator.estimate_from_transcript(transcript)
    finally:
        await close_pool(pool)

    kept_ids = (
        {
            chunk.chunk_id
            for chunk in build_context_block(
                list(retriever.last_results),
                max_input_context_tokens=estimator.max_input_context_tokens,
                use_u_pattern=estimator.use_u_pattern,
            ).kept_chunks
        }
        if retriever.last_results
        else set()
    )
    report = verify_citations(estimate, kept_ids)
    print(_format_report("LIVE", estimate, report))
    return 0


def main(argv: list[str] | None = None) -> int:
    """
    CLI entrypoint for offline controlled or live ``verify_citations`` verification.

    :param argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    :return: Exit code ``0`` on success, ``1`` on failure.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(
        prog="python scripts/verify_citations_s11.py",
        description="Verify line-level RAG citations offline (default) or against the live DB/LLM (--live).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Run RagEstimator against the configured database and LLM instead of the offline proof.",
    )
    parser.add_argument(
        "--transcript",
        type=Path,
        default=_DEFAULT_TRANSCRIPT,
        help=f"Transcript file used with --live (default: {_DEFAULT_TRANSCRIPT}).",
    )
    args = parser.parse_args(argv)

    if args.live:
        if not args.transcript.is_file():
            print(f"Error: transcript file not found: {args.transcript}", file=sys.stderr)
            return 1
        transcript = args.transcript.read_text(encoding="utf-8")
        # psycopg async pools cannot run on Windows' default ProactorEventLoop.
        if sys.platform == "win32":
            return asyncio.run(_run_live(transcript), loop_factory=asyncio.SelectorEventLoop)
        return asyncio.run(_run_live(transcript))
    return _run_offline()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
