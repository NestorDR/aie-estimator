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
from aie_estimator.domain.schemas.embeddings import BudgetComponent, Chunk, ChunkingResult, HistoricalBudget

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)


def _format_component_body(component: BudgetComponent) -> str:
    """
    Format component details shared by component-level and serialized budget renderers.

    :param component: Component line item to render.

    :return: Multi-line component body text.
    """
    return (
        f"Component: {component.name}\n"
        f"Description: {component.description}\n"
        f"Tech stack: {', '.join(component.tech_stack)}\n"
        f"Complexity: {component.complexity}\n"
        f"Estimated hours: {component.estimated_hours}"
    )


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

    Omits ``client_metadata.name`` consistently with ``render_component_text`` so
    flat-text strategies (``recursive``, ``hierarchical`` parents) never leak client names.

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
    return {
        "budget_id": budget.budget_id,
        "component_id": component.component_id,
        "client_sector": budget.client_metadata.sector,
        "main_technology": budget.main_technology,
        "year": budget.year,
        "complexity": component.complexity,
        "estimated_hours": component.estimated_hours,
    }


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
