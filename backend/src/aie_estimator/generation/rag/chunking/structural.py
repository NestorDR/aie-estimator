# src/aie_estimator/generation/rag/chunking/structural.py
"""
Structural 1:1 JSON chunker for component-based historical budgets.

Trusts the normalized ``HistoricalBudget`` structure: each ``BudgetComponent``
becomes one ``Chunk`` with zero overlap and no fixed-size splitting so oversized
descriptions surface directly via ``token_count``.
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
)
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens


class JSONStructuralChunker:
    """Chunks historical budgets 1:1 per component with contextual parent headers."""

    strategy_name: Final[str] = "structural"

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        """
        Produce one contextualized ``Chunk`` per component across all input budgets.

        :param budgets: Ordered list of historical budgets.

        :return: Immutable ``ChunkingResult`` preserving input budget and component order.
        """
        started_at = time.perf_counter()
        chunks: list[Chunk] = []
        # Strict 1:1 component-to-chunk mapping with no overlap or splitting so oversized
        # descriptions surface directly via token_count instead of being silently truncated.
        for budget in budgets:
            for component in budget.components:
                text = render_component_text(budget, component)
                chunks.append(
                    Chunk(
                        chunk_id=f"{budget.budget_id}::{component.component_id}",
                        text=text,
                        metadata=component_metadata(budget, component),
                        token_count=count_tokens(text),
                    )
                )
        return finalize_chunking_result(
            strategy=self.strategy_name,
            budgets_count=len(budgets),
            chunks=chunks,
            started_at=started_at,
        )
