# src/aie_estimator/generation/rag/query_reformulator.py
"""
Async query reformulation service for the RAG retrieval pipeline.

Distills raw, noisy client meeting transcripts into a structured ``EstimationQuery``,
composes unified and per-capability search strings, and projects conservative
corpus-aligned ``SearchFilters``. Reuses ``foundation/llm/`` with a logged degraded
rewrite fallback when primary structured extraction fails.
"""

# --- Python Standard Library ---
from typing import Any, Final, cast, get_args

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field, ValidationError
import structlog

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.llm import GenerationOptions, call_llm
from aie_estimator.foundation.prompts.loader import (
    render_query_reformulation_fallback_prompt,
    render_query_reformulation_prompt,
)
from aie_estimator.schemas.embeddings import Sector
from aie_estimator.schemas.query_reformulation import EstimationQuery, ReformulationResult
from aie_estimator.schemas.search import SearchFilters
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE, DEFAULT_MAX_TOKENS

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()

_CORPUS_SECTORS: Final[frozenset[str]] = frozenset(get_args(Sector))
_MIN_SUB_QUERY_CAPABILITIES: Final[int] = 2


class QueryReformulationError(Exception):
    """Raised when both primary structured extraction and degraded fallback rewrite fail."""


class _RewrittenQuery(BaseModel):
    """Minimal structured wrapper so degraded rewrite reuses ``call_llm`` untouched."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, description="Concise technical English search query.")


def _dedupe_non_blank(items: list[str]) -> list[str]:
    """
    Discard blank entries and deduplicate case-insensitively while preserving order.

    :param items: Pre-stripped string items from ``EstimationQuery``.

    :return: Cleaned list of distinct non-blank strings in original order.
    """
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        lowered = item.lower()
        if not item or lowered in seen:
            continue
        cleaned.append(item)
        seen.add(lowered)
    return cleaned


def compose_search_text(structured_query: EstimationQuery) -> str:
    """
    Compose a single corpus-aligned search string from grounded ``EstimationQuery`` fields.

    Drops empty collections and ``None`` values so missing facts do not inject placeholder noise.

    :param structured_query: Validated ``EstimationQuery`` brief.

    :return: Compact English search string.
    """
    parts: list[str] = [structured_query.function]
    parts.extend(_dedupe_non_blank(structured_query.technologies))
    if structured_query.sector:
        parts.append(structured_query.sector)
    if structured_query.country:
        parts.append(structured_query.country)
    parts.extend(_dedupe_non_blank(structured_query.regulations))
    parts.extend(_dedupe_non_blank(structured_query.constraints))
    return ", ".join(parts)


def compose_search_queries(structured_query: EstimationQuery) -> list[str]:
    """
    Compose retrieval search queries from an ``EstimationQuery``.

    Returns concise per-capability queries when two or more distinct non-blank capabilities are
    present (preventing single-vector dilution and ``plainto_tsquery`` over-constraining).
    When one capability is present, appends it to ``compose_search_text(structured_query)``
    unless already covered, and falls back to ``[compose_search_text(structured_query)]``
    when no capabilities are extracted.

    :param structured_query: Validated ``EstimationQuery`` brief.

    :return: Non-empty ordered list of retrieval query strings.
    """
    capabilities = _dedupe_non_blank(structured_query.capabilities)
    if len(capabilities) >= _MIN_SUB_QUERY_CAPABILITIES:
        return capabilities
    search_text = compose_search_text(structured_query)
    # Preserve single-capability detail alongside full project context without duplicating text already in search_text.
    if len(capabilities) == 1 and capabilities[0].lower() not in search_text.lower():
        return [f"{search_text}, {capabilities[0]}"]
    return [search_text]


def build_search_filters(structured_query: EstimationQuery) -> SearchFilters | None:
    """
    Project corpus-aligned metadata from ``EstimationQuery`` into conservative ``SearchFilters``.

    Only ``sector`` matching the closed ``Sector`` vocabulary is projected into ``client_sectors``;
    free-text technologies, countries, and regulations stay in search text to avoid zero-hit
    exact-match collapses.

    :param structured_query: Validated ``EstimationQuery`` brief.

    :return: ``SearchFilters(client_sectors=[...])`` when ``sector`` matches the corpus vocabulary, else ``None``.
    """
    if structured_query.sector is None:
        return None
    # Project only closed-vocabulary corpus sectors; free-text fields remain in search_text to avoid exact-match 0-hit collapses.
    normalized_sector = structured_query.sector.lower()
    if normalized_sector not in _CORPUS_SECTORS:
        return None
    return SearchFilters(client_sectors=[cast(Sector, normalized_sector)])


class QueryReformulator:
    """Distills raw client meeting transcripts into structured search briefs and retrieval queries."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_FAST_PROFILE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        """
        Initialize the query reformulator with model routing and token budget settings.

        :param model: Logical LLM profile or concrete model identifier.
        :param max_tokens: Maximum output token budget forwarded to ``GenerationOptions``.
        """
        self.model: Final[str] = model
        self.max_tokens: Final[int] = max_tokens

    async def reformulate(self, transcript: str) -> ReformulationResult:
        """
        Reformulate a raw client transcript into a structured ``ReformulationResult``.

        Runs primary structured extraction via ``call_llm``. On ``LLMProviderError`` or
        ``ValidationError``, logs a non-PII ``query_reformulation_fallback`` warning and
        attempts a single degraded rewrite pass; raises ``QueryReformulationError`` if both fail.

        :param transcript: Raw client meeting transcript text.

        :return: ``ReformulationResult`` containing structured query, search text, sub-queries, and filters.
        :raises ValueError: If ``transcript`` is empty or whitespace-only.
        :raises QueryReformulationError: If both primary extraction and degraded fallback fail.
        """
        cleaned_transcript = transcript.strip()
        if not cleaned_transcript:
            raise ValueError("Transcript cannot be blank.")

        transcript_chars = len(cleaned_transcript)
        opts = GenerationOptions(model=self.model, max_tokens=self.max_tokens)
        used_fallback = False

        try:
            system_prompt, user_prompt = render_query_reformulation_prompt(transcript=cleaned_transcript)
            response = await call_llm(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                opts=opts,
                response_model=EstimationQuery,
            )
            structured_query = EstimationQuery.model_validate(response.get("result"))
        except (LLMProviderError, ValidationError) as e:
            log.warning(
                "query_reformulation_fallback",
                reason="structured_extraction_failed",
                error_type=type(e).__name__,
                model=self.model,
                transcript_chars=transcript_chars,
            )
            used_fallback = True
            structured_query, response = await self._run_fallback(
                transcript=cleaned_transcript,
                transcript_chars=transcript_chars,
                opts=opts,
            )

        search_text = compose_search_text(structured_query)
        sub_queries = compose_search_queries(structured_query)
        filters = build_search_filters(structured_query)
        reported_model = response.get("model") or self.model
        cost_usd = response.get("cost_usd")
        active_filters = list(filters.active_field_names()) if filters is not None else []

        log.info(
            "query_reformulation_completed",
            model=reported_model,
            used_fallback=used_fallback,
            capability_count=len(_dedupe_non_blank(structured_query.capabilities)),
            sub_query_count=len(sub_queries),
            active_filters=active_filters,
            cost_usd=cost_usd,
        )
        return ReformulationResult(
            query=structured_query,
            search_text=search_text,
            sub_queries=sub_queries,
            filters=filters,
            used_fallback=used_fallback,
            model=reported_model,
            cost_usd=cost_usd,
        )

    async def _run_fallback(
        self,
        *,
        transcript: str,
        transcript_chars: int,
        opts: GenerationOptions,
    ) -> tuple[EstimationQuery, dict[str, Any]]:
        """
        Execute the single degraded rewrite pass when primary structured extraction fails.

        :param transcript: Stripped client transcript text.
        :param transcript_chars: Character length of the stripped transcript for non-PII logging.
        :param opts: ``GenerationOptions`` controlling model and token budget.

        :return: Tuple of degraded ``EstimationQuery`` and raw provider response dictionary.
        :raises QueryReformulationError: If the degraded rewrite call fails or returns invalid output.
        """
        try:
            fallback_system, user_prompt = render_query_reformulation_fallback_prompt(transcript=transcript)
            response = await call_llm(
                user_prompt=user_prompt,
                system_prompt=fallback_system,
                opts=opts,
                response_model=_RewrittenQuery,
            )
            rewritten = _RewrittenQuery.model_validate(response.get("result"))
        except (LLMProviderError, ValidationError) as e:
            log.error(
                "query_reformulation_failed",
                error_type=type(e).__name__,
                model=self.model,
                transcript_chars=transcript_chars,
            )
            raise QueryReformulationError(
                f"Query reformulation failed after primary and fallback attempts: {type(e).__name__}"
            ) from e

        # Wrap the single rewritten sentence in EstimationQuery so reformulate() runs one shared assembly and logging path.
        return EstimationQuery(function=rewritten.query), response
