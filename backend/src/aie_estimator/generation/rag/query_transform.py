# src/aie_estimator/generation/rag/query_transform.py
"""
Lightweight async search query transformation service (``passthrough``, ``expansion``, ``decomposition``).

Gates short crisp queries deterministically at zero LLM (Large Language Model) cost,
rewrites phrasing-mismatched single-intent queries into bounded paraphrases, and splits
compound multi-topic queries into self-contained sub-queries. Kept separate from
``QueryReformulator`` because search rewriting fails open to ``passthrough`` while
transcript reformulation fails closed.
"""

# --- Python Standard Library ---
from dataclasses import dataclass
import re
import time
from typing import Annotated, Final

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
import structlog

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.llm import GenerationOptions, call_llm
from aie_estimator.foundation.prompts.loader import render_query_transform_prompt
from aie_estimator.schemas.search import TransformStrategy
from aie_estimator.settings import DEFAULT_QUERY_TRANSFORM_MAX_SUBQUERIES
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE, DEFAULT_MAX_TOKENS

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()

_PASSTHROUGH_MAX_WORDS: Final[int] = 6
_DECOMPOSITION_MIN_WORDS: Final[int] = 25
_DECOMPOSITION_MIN_CONNECTORS: Final[int] = 2
_DECOMPOSITION_MIN_SENTENCES: Final[int] = 2
_TOPIC_CONNECTORS: Final[tuple[str, ...]] = (" and ", ",", ";", " plus ", " also ")
# Split on sentence-ending punctuation followed by whitespace or end-of-string so decimals like "2.0" or "Node.js" stay one sentence.
_SENTENCE_SPLIT_PATTERN: Final[re.Pattern[str]] = re.compile(r"[.!?]+(?:\s+|$)")


@dataclass(frozen=True, slots=True)
class QueryTransformResult:
    """Outcome of search query gating and optional LLM transformation."""

    technique: TransformStrategy
    sub_queries: list[str]
    transform_time_ms: int


class _QueryTransformation(BaseModel):
    """Internal structured response envelope for bounded query transformation."""

    model_config = ConfigDict(extra="forbid")

    sub_queries: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]] = Field(
        min_length=1,
        max_length=DEFAULT_QUERY_TRANSFORM_MAX_SUBQUERIES,
        description="Bounded list of concise technical English search sub-queries.",
    )


def choose_technique(query: str) -> TransformStrategy:
    """
    Deterministically classify a search query into ``passthrough``, ``expansion``, or ``decomposition``.

    Queries shorter than 6 words stay ``passthrough`` at zero LLM cost; queries with at least
    25 words, 2 topic connectors, or 2 sentences route to ``decomposition``; all remaining
    mid-length queries route to ``expansion``.

    :param query: Raw natural-language search query.

    :return: Selected ``TransformStrategy`` literal.
    """
    stripped = query.strip()
    words = stripped.split()
    # Short queries (< 6 words) are already focused keywords, so skip the LLM call to save 200-1000 ms and $0 cost.
    if len(words) < _PASSTHROUGH_MAX_WORDS:
        return "passthrough"

    lowered = stripped.lower()
    connector_count = sum(lowered.count(connector) for connector in _TOPIC_CONNECTORS)
    sentence_count = len([part for part in _SENTENCE_SPLIT_PATTERN.split(stripped) if part.strip()])
    # Long queries (>= 25 words) or queries with >= 2 connectors/sentences usually bundle separate workstreams that dilute one embedding vector.
    if (
        len(words) >= _DECOMPOSITION_MIN_WORDS
        or connector_count >= _DECOMPOSITION_MIN_CONNECTORS
        or sentence_count >= _DECOMPOSITION_MIN_SENTENCES
    ):
        return "decomposition"

    return "expansion"


def _dedupe_sub_queries(raw_queries: list[str], *, max_subqueries: int) -> list[str]:
    """
    Deduplicate validated sub-queries case-insensitively while preserving order and cap to ``max_subqueries``.

    :param raw_queries: Pre-stripped, non-empty candidate query strings validated by Pydantic.
    :param max_subqueries: Configured maximum number of sub-queries to retain.

    :return: Distinct sub-queries up to ``max_subqueries``.
    """
    deduped: list[str] = []
    seen: set[str] = set()
    for query in raw_queries:
        lowered = query.lower()
        if lowered in seen:
            continue
        deduped.append(query)
        seen.add(lowered)
        if len(deduped) >= max_subqueries:
            break
    return deduped


class QueryTransformer:
    """Transforms search queries into bounded sub-queries with fail-open ``passthrough`` degradation."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_FAST_PROFILE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_subqueries: int = DEFAULT_QUERY_TRANSFORM_MAX_SUBQUERIES,
    ) -> None:
        """
        Initialize the query transformer with model routing, token budget, and sub-query ceiling.

        :param model: Logical LLM profile or concrete model identifier.
        :param max_tokens: Maximum output token budget forwarded to ``GenerationOptions``.
        :param max_subqueries: Maximum number of transformed sub-queries to keep (1-4).
        """
        self.model: Final[str] = model
        self.max_tokens: Final[int] = max_tokens
        self.max_subqueries: Final[int] = max_subqueries

    async def transform(self, query: str) -> QueryTransformResult:
        """
        Gate and optionally transform ``query`` into 1..``max_subqueries`` retrieval strings.

        Short queries bypass the LLM immediately. On ``LLMProviderError``, ``ValidationError``,
        or blank structured output, logs a non-PII ``query_transform_fallback`` warning and
        degrades to ``technique="passthrough"`` with ``[cleaned_query]``.

        :param query: Natural-language search query.

        :return: ``QueryTransformResult`` describing the applied technique, sub-queries, and timing.
        :raises ValueError: If ``query`` is empty or whitespace-only.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query cannot be blank.")

        started_at = time.perf_counter()
        technique = choose_technique(cleaned_query)

        if technique == "passthrough":
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            log.info(
                "query_transform_completed",
                technique="passthrough",
                sub_query_count=1,
                transform_time_ms=elapsed_ms,
                model=None,
                cost_usd=None,
            )
            return QueryTransformResult(
                technique="passthrough",
                sub_queries=[cleaned_query],
                transform_time_ms=elapsed_ms,
            )

        opts = GenerationOptions(model=self.model, max_tokens=self.max_tokens)
        try:
            system_prompt, user_prompt = render_query_transform_prompt(
                strategy=technique,
                query=cleaned_query,
                max_subqueries=self.max_subqueries,
            )
            response = await call_llm(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                opts=opts,
                response_model=_QueryTransformation,
            )
            transformed = _QueryTransformation.model_validate(response.get("result"))
        except (LLMProviderError, ValidationError) as e:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            # Search endpoints only require embeddings + PostgreSQL, so chat LLM or schema failures degrade safely to the original query.
            log.warning(
                "query_transform_fallback",
                reason="transformation_failed",
                error_type=type(e).__name__,
                model=self.model,
                transform_time_ms=elapsed_ms,
            )
            return QueryTransformResult(
                technique="passthrough",
                sub_queries=[cleaned_query],
                transform_time_ms=elapsed_ms,
            )

        reported_model = response.get("model") or self.model
        cost_usd = response.get("cost_usd")
        sub_queries = _dedupe_sub_queries(
            transformed.sub_queries,
            max_subqueries=self.max_subqueries,
        )
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)

        log.info(
            "query_transform_completed",
            technique=technique,
            sub_query_count=len(sub_queries),
            transform_time_ms=elapsed_ms,
            model=reported_model,
            cost_usd=cost_usd,
        )
        return QueryTransformResult(
            technique=technique,
            sub_queries=sub_queries,
            transform_time_ms=elapsed_ms,
        )
