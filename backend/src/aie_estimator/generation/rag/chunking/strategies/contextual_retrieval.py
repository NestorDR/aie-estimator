# src/aie_estimator/generation/rag/chunking/strategies/contextual_retrieval.py
"""
Async Contextual Retrieval chunker using Anthropic ephemeral prompt caching.

Situates each component chunk within its parent budget by caching
``<document>{parent_doc}</document>`` in Anthropic's prompt cache, priming the
first component per budget before concurrent component calls, and reporting
cache-write and cache-read USD costs.
"""

# --- Python Standard Library ---
import asyncio
import time
from typing import Any, Final

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
import structlog

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import BudgetComponent, Chunk, ChunkingResult, HistoricalBudget
from aie_estimator.foundation.llm.pricing import estimate_cached_cost
from aie_estimator.generation.rag.chunking.helpers import (
    component_metadata,
    finalize_chunking_result,
    render_component_text,
    serialize_budget,
)
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.settings import get_settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

_MAX_CONTEXT_TOKENS: Final[int] = 200
_CHUNK_CONTEXT_PROMPT: Final[str] = (
    "Here is the chunk we want to situate within the whole document:\n"
    "<chunk>\n{chunk}\n</chunk>\n\n"
    "Please give a short succinct context to situate this chunk within the "
    "overall document for the purposes of improving search retrieval of the "
    "chunk. Answer only with the succinct context and nothing else."
)


class ContextualRetrievalChunker:
    """Async chunking strategy implementing Anthropic Contextual Retrieval with prompt caching."""

    strategy_name: Final[str] = "contextual_retrieval"

    def __init__(
        self,
        client: AsyncAnthropic,
        *,
        model: str | None = None,
        max_concurrency: int | None = None,
    ) -> None:
        """
        Initialize the contextual retrieval chunker with an ``AsyncAnthropic`` client.

        :param client: Authenticated ``AsyncAnthropic`` client instance.
        :param model: Anthropic model identifier (defaults to settings).
        :param max_concurrency: Limits the number of concurrent Anthropic ``messages.create`` calls running at the same time (defaults to ``settings.chunking_llm_max_concurrency``).
        """
        settings = get_settings()
        self._client = client
        self._model = model or settings.contextual_chunker_model
        self._max_concurrency = max_concurrency or settings.chunking_llm_max_concurrency

    async def _situate_component(
        self,
        semaphore: asyncio.Semaphore,
        system_blocks: list[dict[str, Any]],
        budget: HistoricalBudget,
        component: BudgetComponent,
    ) -> tuple[Chunk, float]:
        """
        Enrich a single component chunk with situating context under ``semaphore``.

        :param semaphore: Limits the number of concurrent Anthropic ``messages.create`` calls running at the same time (configured by ``self._max_concurrency``).
        :param system_blocks: Cached ``<document>`` system block list for the parent budget.
        :param budget: Parent historical budget.
        :param component: Component line item to situate.

        :return: Tuple of enriched (or fallback) ``Chunk`` and call cost in USD.
        """
        base_text = render_component_text(budget, component)
        context = ""
        cost_usd = 0.0

        async with semaphore:
            try:
                response = await self._client.messages.create(
                    model=self._model,
                    max_tokens=_MAX_CONTEXT_TOKENS,
                    system=system_blocks,
                    messages=[
                        {
                            "role": "user",
                            "content": _CHUNK_CONTEXT_PROMPT.format(chunk=base_text),
                        }
                    ],
                )
                first_block = response.content[0] if response.content else None
                context = getattr(first_block, "text", "").strip() if first_block is not None else ""
                usage = getattr(response, "usage", None)
                if usage is not None:
                    cost_usd = (
                        estimate_cached_cost(
                            model=self._model,
                            tokens_in=getattr(usage, "input_tokens", 0) or 0,
                            tokens_out=getattr(usage, "output_tokens", 0) or 0,
                            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
                            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
                        )
                        or 0.0
                    )
            except Exception as e:
                log.warning(
                    "contextual_enrichment_failed",
                    budget_id=budget.budget_id,
                    component_id=component.component_id,
                    error_type=type(e).__name__,
                    error=str(e)[:200],
                )

        enriched = f"{context}\n\n{base_text}" if context else base_text
        chunk = Chunk(
            chunk_id=f"{budget.budget_id}::{component.component_id}",
            text=enriched,
            metadata={
                **component_metadata(budget, component),
                "generated_context": context,
            },
            token_count=count_tokens(enriched),
        )
        return chunk, cost_usd

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        """
        Enrich all component chunks across ``budgets`` using cached parent documents.

        :param budgets: Ordered list of historical budgets to chunk.

        :return: Immutable ``ChunkingResult`` with contextualized chunks and USD cost telemetry.
        """
        started_at = time.perf_counter()
        # Limits the number of concurrent Anthropic messages.create calls running at the same time.
        semaphore = asyncio.Semaphore(self._max_concurrency)
        chunks: list[Chunk] = []
        extra_api_calls = 0
        extra_cost_usd = 0.0

        for budget in budgets:
            parent_doc = serialize_budget(budget)
            system_blocks: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": f"<document>\n{parent_doc}\n</document>",
                    "cache_control": {"type": "ephemeral"},
                }
            ]
            # Prime the ephemeral document cache with the first component before fanning out
            # the remaining components concurrently so parallel calls hit the warm cache.
            budget_results = [
                await self._situate_component(semaphore, system_blocks, budget, budget.components[0])
            ]

            if len(budget.components) > 1:
                # One coroutine per remaining component (_situate_component): enriches it with situating context.
                # _situate_component catches Exception for per-component fallback, so gather preserves order directly;
                # switch to asyncio.TaskGroup if tasks ever propagate errors and need sibling cancellation.
                remaining = await asyncio.gather(
                    *(
                        self._situate_component(semaphore, system_blocks, budget, component)
                        for component in budget.components[1:]
                    )
                )
                budget_results.extend(remaining)

            for chunk, call_cost in budget_results:
                chunks.append(chunk)
                extra_api_calls += 1
                extra_cost_usd += call_cost

        return finalize_chunking_result(
            strategy=self.strategy_name,
            budgets_count=len(budgets),
            chunks=chunks,
            started_at=started_at,
            extra_api_calls=extra_api_calls,
            extra_cost_usd=round(extra_cost_usd, 6),
        )
