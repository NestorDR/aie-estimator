# src/aie_estimator/generation/rag/chunking/helpers.py
"""
Shared rendering, serialization, metadata, and telemetry helpers for RAG chunkers.

Centralizes client-safe budget formatting (omitting ``client_metadata.name``) and
homogeneous ``budget_chunking_completed`` logging so all chunking strategies
produce uniform metadata and telemetry without duplicating logic.
"""

# --- Python Standard Library ---
import time
from typing import Any, Final

# --- Third Party Libraries ---
import structlog

# --- App modules ---
from aie_estimator.schemas.embeddings import (
    BudgetComponent,
    Chunk,
    ChunkingResult,
    ChunkingStrategy,
    HistoricalBudget,
)

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

_DEFAULT_BUDGET_CHUNK_TYPE: Final[str] = "budget_component"
_STRATEGY_CHUNK_TYPES: Final[dict[ChunkingStrategy | None, str]] = {
    "propositional": "budget_proposition",
    "recursive": "budget_segment",
    "semantic": "budget_segment",
}


def _format_component_body(component: BudgetComponent) -> str:
    """
    Format component details shared by component-level and serialized budget renderers.

    :param component: Component line item to render.

    :return: Multi-line component body text.
    """
    lines = [f"Component: {component.name}"]
    if component.module is not None:
        lines.append(f"Module: {component.module}")
    lines.extend(
        [
            f"Description: {component.description}",
            f"Tech stack: {', '.join(component.tech_stack)}",
            f"Complexity: {component.complexity}",
            f"Estimated hours: {component.estimated_hours}",
        ]
    )
    return "\n".join(lines)


def render_component_text(budget: HistoricalBudget, component: BudgetComponent) -> str:
    """
    Render parent budget context and component details into embeddable text.

    Omits ``client_metadata.name`` so embeddings capture technical and sector
    semantics without leaking client company names into vector representations.

    :param budget: Parent historical budget providing project context.
    :param component: Component line item to render.

    :return: Contextualized text string sent to the embeddings API.
    """
    # Contextual header anchors standalone component names in project/sector semantics while
    # omitting client_metadata.name so vectors stay free of client brand names.
    return (
        f"[Project: {budget.project_summary}]\n"
        f"[Client sector: {budget.client_metadata.sector} | Year: {budget.year} | Main tech: {budget.main_technology}]\n"
        f"\n"
        f"{_format_component_body(component)}"
    )


def serialize_budget(budget: HistoricalBudget) -> str:
    """
    Serialize an entire ``HistoricalBudget`` into client-safe prose for document-level chunkers.

    Omits ``client_metadata.name`` to avoid including it explicitly in the serialized budget;
     ``render_component_text`` follows the same rule for component text.

    :param budget: Historical budget to serialize.

    :return: Serialized budget text with project header and all component blocks.
    """
    header = (
        f"[Project: {budget.project_summary}]\n"
        f"[Client sector: {budget.client_metadata.sector} | Year: {budget.year} | "
        f"Main tech: {budget.main_technology} | Total hours: {budget.total_estimated_hours}]"
    )
    bodies = [_format_component_body(component) for component in budget.components]
    return "\n\n".join([header, *bodies])


def component_metadata(budget: HistoricalBudget, component: BudgetComponent) -> dict[str, Any]:
    """
    Build filterable, non-embedded metadata for a component chunk.

    Omits ``client_metadata.name`` so filterable payloads remain free of client
    company names.

    :param budget: Parent historical budget.
    :param component: Component line item.

    :return: Dictionary of filterable chunk metadata fields.
    """
    metadata: dict[str, Any] = {
        "budget_id": budget.budget_id,
        "component_id": component.component_id,
        "client_sector": budget.client_metadata.sector,
        "main_technology": budget.main_technology,
        "year": budget.year,
        "complexity": component.complexity,
        "estimated_hours": component.estimated_hours,
        # Copy so downstream JSONB enrichment or callers cannot mutate the schema's list.
        "tech_stack": list(component.tech_stack),
    }
    if component.module is not None:
        metadata["module"] = component.module
    return metadata


def finalize_chunking_result(
    strategy: str,
    items_count: int,
    chunks: list[Chunk],
    started_at: float,
    extra_api_calls: int = 0,
    extra_cost_usd: float = 0.0,
    *,
    event_name: str = "budget_chunking_completed",
    item_key: str = "budgets",
) -> ChunkingResult:
    """
    Emit homogeneous chunking telemetry and build ``ChunkingResult``.

    :param strategy: Strategy identifier recorded in the structured log event.
    :param items_count: Number of input documents/budgets processed.
    :param chunks: Ordered list of produced chunks.
    :param started_at: ``time.perf_counter()`` timestamp captured at chunking start.
    :param extra_api_calls: Auxiliary API calls executed during chunking.
    :param extra_cost_usd: Auxiliary API cost in USD incurred during chunking.
    :param event_name: Structured log event name (defaults to ``budget_chunking_completed``).
    :param item_key: Structured log field name for the processed item count.

    :return: Immutable ``ChunkingResult`` carrying chunks and telemetry.
    """
    total_tokens = sum(chunk.token_count for chunk in chunks)
    latency_ms = round((time.perf_counter() - started_at) * 1000, 1)

    # Log aggregate counters only (never raw chunk text or client names), matching embedding_batch_completed.
    log.info(
        event_name,
        strategy=strategy,
        **{item_key: items_count},
        chunks=len(chunks),
        tokens=total_tokens,
        latency_ms=latency_ms,
    )
    return ChunkingResult(
        chunks=chunks,
        extra_api_calls=extra_api_calls,
        extra_cost_usd=extra_cost_usd,
        latency_ms=latency_ms,
    )


def derive_chunk_type(chunk: Chunk, strategy: ChunkingStrategy | None = None) -> str:
    """
    Derive the canonical ``chunks.chunk_type`` label for a chunk and strategy.

    Respects explicit non-empty ``chunk.metadata["chunk_type"]`` first (such as
    ``"transcript_topic"`` from ``TopicSegmentationChunker``), then maps budget
    strategies deterministically to ``budget_parent``, ``budget_proposition``,
    ``budget_segment``, or ``budget_component``.

    :param chunk: Produced chunk whose metadata may carry ``chunk_type`` or ``level``.
    :param strategy: Budget chunking strategy identifier, or None when unknown.

    :return: Canonical ``chunks.chunk_type`` string.
    """
    # Respect explicit per-chunk types (e.g., TopicSegmentationChunker's "transcript_topic") before strategy defaults.
    explicit = chunk.metadata.get("chunk_type")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()

    if strategy == "hierarchical" and chunk.metadata.get("level") == "parent":
        return "budget_parent"
    return _STRATEGY_CHUNK_TYPES.get(strategy, _DEFAULT_BUDGET_CHUNK_TYPE)


def build_chunk_metadata(chunk: Chunk) -> dict[str, Any]:
    """
    Build a JSONB-ready chunk metadata dict without mutating ``chunk.metadata``.

    Preserves ``chunk_id`` and ``token_count`` alongside existing filterable
    attributes so Session 7 identifiers and ``parent_chunk_id`` references
    survive persistence round-trips without duplicating document-level ``strategy``.

    :param chunk: Produced chunk carrying filterable metadata.

    :return: New metadata dictionary ready for JSONB persistence.
    """
    # Shallow-copy so downstream persistence enrichment never mutates caller-owned Chunk.metadata.
    enriched = dict(chunk.metadata)
    enriched["chunk_id"] = chunk.chunk_id
    enriched["token_count"] = chunk.token_count
    return enriched
