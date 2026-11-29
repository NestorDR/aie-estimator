# src/aie_estimator/generation/rag/chunking/strategies/hierarchical.py
"""
Hierarchical parent-child chunker for component-based historical budgets.

Indexes two granularities per budget: a parent chunk carrying the full
client-safe serialized budget for generator context, and child chunks per
component carrying ``parent_chunk_id`` for high-recall retrieval.
"""

# --- Python Standard Library ---
import time
from typing import Final

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import Chunk, ChunkingResult, HistoricalBudget
from aie_estimator.generation.rag.chunking.helpers import (
    component_metadata,
    finalize_chunking_result,
    render_component_text,
    serialize_budget,
)
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens


class HierarchicalChunker:
    """Emits a budget-level parent chunk and component-level child chunks per budget."""

    strategy_name: Final[str] = "hierarchical"

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        """
        Produce parent and child chunks with flat JSONB-compatible hierarchy metadata.

        :param budgets: Ordered list of historical budgets.

        :return: Immutable ``ChunkingResult`` with parent followed by child chunks per budget.
        """
        started_at = time.perf_counter()
        chunks: list[Chunk] = []
        for budget in budgets:
            # Emit full-budget parent ahead of its children
            parent_id = f"{budget.budget_id}::parent"
            parent_text = serialize_budget(budget)
            chunks.append(
                Chunk(
                    chunk_id=parent_id,
                    text=parent_text,
                    metadata={
                        "budget_id": budget.budget_id,
                        "client_sector": budget.client_metadata.sector,
                        "main_technology": budget.main_technology,
                        "year": budget.year,
                        "level": "parent",
                    },
                    token_count=count_tokens(parent_text),
                )
            )
            for component in budget.components:
                child_text = render_component_text(budget, component)
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::{component.component_id}",
                        text=child_text,
                        metadata={
                            **component_metadata(budget, component),
                            "level": "child",
                            "parent_chunk_id": parent_id,
                        },
                        token_count=count_tokens(child_text),
                    )
                )
        return finalize_chunking_result(
            strategy=self.strategy_name,
            budgets_count=len(budgets),
            chunks=chunks,
            started_at=started_at,
        )
