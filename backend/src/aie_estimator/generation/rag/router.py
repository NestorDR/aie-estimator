# src/aie_estimator/generation/rag/router.py
"""
Cascading multi-document-type query router for logical PostgreSQL vector partitioning.

Resolves which document types (``historical_budget``, ``meeting_transcript``, ``technical_doc``)
to search using the cheapest sufficient signal:
Level 0 explicit ``filters.document_types`` pins, Level 1 deterministic English regex rules,
Level 2 bounded structured LLM classification, and Level 3 all-types fallback.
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
from aie_estimator.foundation.prompts.loader import render_query_routing_prompt
from aie_estimator.schemas.embeddings import DOCUMENT_TYPES, DocumentType
from aie_estimator.schemas.search import RoutingLevel
from aie_estimator.utils.constants import DEFAULT_FAST_PROFILE, DEFAULT_MAX_TOKENS

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()

# Precompile English rules with re.IGNORECASE so mixed-case terms (e.g., "API reference") match without lowercasing.
_DOCUMENT_TYPE_RULE_PATTERNS: Final[dict[DocumentType, tuple[re.Pattern[str], ...]]] = {
    "historical_budget": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\bbudget(s)?\b",
            r"\bquote(s|d)?\b",
            r"\bestimat(e|ed|ion|es)\b",
            r"\bcost(s|ed)?\b",
            r"\bhours?\b",
            r"\bhow much\b",
            r"\bprice(s|d)?\b",
        )
    ),
    "meeting_transcript": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\bmeeting(s)?\b",
            r"\btranscript(s)?\b",
            r"\bcall(s)?\b",
            r"\bdiscuss(ed|ion)?\b",
            r"\bclient (said|asked|wants?|mentioned)\b",
            r"\bkick-?off\b",
            r"\bstand-?up\b",
        )
    ),
    "technical_doc": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\bdocument(ation|s)?\b",
            r"\bspec(ification)?s?\b",
            r"\bAPI reference\b",
            r"\barchitecture\b",
            r"\bhow (do|to) (we|i) (implement|configure|integrate)\b",
            r"\brunbook\b",
            r"\bversion\b",
        )
    ),
}


class RouteClassification(BaseModel):
    """Structured output contract emitted by the Level 2 LLM document-type classifier."""

    model_config = ConfigDict(extra="forbid")

    targets: list[DocumentType] = Field(
        min_length=1,
        max_length=len(DOCUMENT_TYPES),
        description="Target document types to search; multiple targets represent genuine cross-family ambiguity.",
    )
    reason: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description="One-sentence justification for the selected target document types.",
    )


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Resolved routing outcome carrying target document types, tier, reason, and elapsed latency."""

    targets: list[DocumentType]
    level: RoutingLevel
    reason: str
    routing_time_ms: int = 0


def match_document_type_rules(query: str) -> list[DocumentType]:
    """
    Match deterministic English case-insensitive vocabulary rules against ``query``.

    :param query: Natural-language search query string.

    :return: Matching ``DocumentType`` targets in canonical order, or an empty list when no rule fires.
    """
    return [
        document_type
        for document_type in DOCUMENT_TYPES
        if any(pattern.search(query) for pattern in _DOCUMENT_TYPE_RULE_PATTERNS[document_type])
    ]


def resolve_explicit_route(document_types: list[DocumentType] | None) -> RoutingDecision | None:
    """
    Resolve Level 0 explicit routing from ``filters.document_types``.

    :param document_types: Optional caller-supplied ``filters.document_types`` pin.

    :return: Explicit ``RoutingDecision`` when ``document_types`` is provided, or ``None`` otherwise.
    """
    if document_types:
        targets = list(dict.fromkeys(document_types))
        return RoutingDecision(
            targets=targets,
            level="explicit",
            reason="Caller specified document_types.",
            routing_time_ms=0,
        )
    return None


def resolve_rules_route(query: str, *, started_at: float | None = None) -> RoutingDecision | None:
    """
    Evaluate Level 1 vocabulary rules and emit non-PII telemetry when at least one rule matches.

    :param query: Cleaned natural-language search query.
    :param started_at: Optional monotonic timestamp used to compute ``routing_time_ms``.

    :return: ``RoutingDecision`` with ``level="rules"`` on match, or ``None`` when no rule fires.
    """
    t0 = time.perf_counter() if started_at is None else started_at
    hits = match_document_type_rules(query)
    if not hits:
        return None
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    log.info(
        "query_routing_completed",
        level="rules",
        document_types=hits,
        routing_time_ms=elapsed_ms,
        model=None,
        cost_usd=None,
    )
    return RoutingDecision(
        targets=hits,
        level="rules",
        reason=f"Vocabulary matched document types: {', '.join(hits)}.",
        routing_time_ms=elapsed_ms,
    )


def fallback_all_document_types(*, routing_time_ms: int = 0) -> RoutingDecision:
    """
    Construct the Level 3 fail-open decision searching every routable document type.

    :param routing_time_ms: Elapsed routing latency in milliseconds.

    :return: ``RoutingDecision`` targeting all routable document types with ``level="fallback"``.
    """
    return RoutingDecision(
        targets=list(DOCUMENT_TYPES),
        level="fallback",
        reason="No rule or classifier signal; searching all document types.",
        routing_time_ms=routing_time_ms,
    )


class QueryRouter:
    """Cascading Level 1/2/3 query router with bounded structured LLM classification."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_FAST_PROFILE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        """
        Initialize the router with the configured LLM profile and token budget.

        :param model: Logical LLM profile or concrete model identifier.
        :param max_tokens: Maximum output token budget forwarded to ``GenerationOptions``.
        """
        self.model: Final[str] = model
        self.max_tokens: Final[int] = max_tokens

    async def route(self, query: str) -> RoutingDecision:
        """
        Route ``query`` through Level 1 regex rules, Level 2 LLM classification, and Level 3 fallback.

        :param query: Natural-language search query.

        :return: Resolved ``RoutingDecision`` with deduplicated targets and timing.
        :raises ValueError: If ``query`` is empty or whitespace-only.
        """
        cleaned_query = query.strip()
        if not cleaned_query:
            raise ValueError("Query cannot be blank.")

        started_at = time.perf_counter()
        rules_decision = resolve_rules_route(cleaned_query, started_at=started_at)
        if rules_decision is not None:
            return rules_decision

        opts = GenerationOptions(model=self.model, max_tokens=self.max_tokens)
        try:
            system_prompt, user_prompt = render_query_routing_prompt(query=cleaned_query)
            response = await call_llm(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                opts=opts,
                response_model=RouteClassification,
            )
            classification = RouteClassification.model_validate(response.get("result"))
        except (LLMProviderError, ValidationError) as e:
            elapsed_ms = int((time.perf_counter() - started_at) * 1000)
            log.warning(
                "query_routing_fallback",
                reason="classification_failed",
                error_type=type(e).__name__,
                model=self.model,
                routing_time_ms=elapsed_ms,
            )
            return fallback_all_document_types(routing_time_ms=elapsed_ms)

        targets = list(dict.fromkeys(classification.targets))
        reported_model = response.get("model") or self.model
        cost_usd = response.get("cost_usd")
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)

        log.info(
            "query_routing_completed",
            level="classifier",
            document_types=targets,
            routing_time_ms=elapsed_ms,
            model=reported_model,
            cost_usd=cost_usd,
        )
        return RoutingDecision(
            targets=targets,
            level="classifier",
            reason=classification.reason,
            routing_time_ms=elapsed_ms,
        )
