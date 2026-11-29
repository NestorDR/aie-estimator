# src/aie_estimator/generation/rag/chunking/strategies/propositional.py
"""
Async propositional decomposition chunker backed by ``foundation/llm``.

Decomposes each budget component into self-contained atomic propositions via
``call_llm()`` under bounded concurrency, falling back to the rendered
component text on LLM failure so no content is silently dropped.
"""

# --- Python Standard Library ---
import asyncio
import time
from typing import Final

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field
import structlog

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import BudgetComponent, Chunk, ChunkingResult, HistoricalBudget
from aie_estimator.foundation.llm import GenerationOptions, call_llm
from aie_estimator.generation.rag.chunking.helpers import (
    component_metadata,
    finalize_chunking_result,
    render_component_text,
)
from aie_estimator.generation.rag.embedding.tokenizer import count_tokens
from aie_estimator.settings import get_settings

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)

_MAX_PROPOSITION_TOKENS: Final[int] = 1024
_SYSTEM_PROMPT: Final[str] = (
    "Decompose the following content into clear, simple, self-contained propositions. "
    "Each proposition must:\n"
    "1. Express a single atomic fact.\n"
    "2. Be understandable on its own, without the surrounding text.\n"
    "3. Resolve pronouns and references to the explicit entity they refer to "
    "(e.g. replace 'it' with the component name).\n"
    "Return the list of propositions."
)


class _Propositions(BaseModel):
    """Structured LLM output containing atomic propositions for a component."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    propositions: list[str] = Field(default_factory=list)


class PropositionalChunker:
    """Async chunking strategy that decomposes each component into atomic propositions."""

    strategy_name: Final[str] = "propositional"

    def __init__(self, *, model: str | None = None, max_concurrency: int | None = None) -> None:
        """
        Initialize the propositional chunker from explicit overrides or settings.

        :param model: Model or LiteLLM routing profile for proposition extraction.
        :param max_concurrency: Limits the number of concurrent ``call_llm`` calls running at the same time (defaults to ``settings.chunking_llm_max_concurrency``).
        """
        settings = get_settings()
        self._model = model or settings.propositional_chunker_model
        self._max_concurrency = max_concurrency or settings.chunking_llm_max_concurrency

    async def _decompose_component(
        self,
        semaphore: asyncio.Semaphore,
        budget: HistoricalBudget,
        component: BudgetComponent,
    ) -> tuple[list[Chunk], float]:
        """
        Decompose a single component under ``semaphore`` with graceful fallback.

        :param semaphore: Limits the number of concurrent ``call_llm`` calls running at the same time (configured by ``self._max_concurrency``).
        :param budget: Parent historical budget.
        :param component: Component to decompose.

        :return: Tuple of ordered chunks for the component and call cost in USD.
        """
        base_text = render_component_text(budget, component)
        cost_usd = 0.0
        propositions: list[str] = []

        async with semaphore:
            try:
                response = await call_llm(
                    user_prompt=base_text,
                    system_prompt=_SYSTEM_PROMPT,
                    opts=GenerationOptions(model=self._model, max_tokens=_MAX_PROPOSITION_TOKENS),
                    response_model=_Propositions,
                )
                result = response["result"]
                if isinstance(result, _Propositions):
                    propositions = [item for item in result.propositions if item]
                cost_usd = float(response.get("cost_usd") or 0.0)
            except Exception as e:
                log.warning(
                    "propositional_decomposition_failed",
                    budget_id=budget.budget_id,
                    component_id=component.component_id,
                    error_type=type(e).__name__,
                    error=str(e)[:200],
                )
            else:
                if not propositions:
                    log.warning(
                        "propositional_decomposition_failed",
                        budget_id=budget.budget_id,
                        component_id=component.component_id,
                        reason="empty_propositions",
                    )

        if not propositions:
            # Retain the full rendered component text so a failed or empty LLM response never drops content.
            propositions = [base_text]

        base_meta = component_metadata(budget, component)
        component_chunks = [
            Chunk(
                chunk_id=f"{budget.budget_id}::{component.component_id}::prop{idx}",
                text=proposition,
                metadata={**base_meta, "proposition": idx},
                token_count=count_tokens(proposition),
            )
            for idx, proposition in enumerate(propositions)
        ]
        return component_chunks, cost_usd

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        """
        Decompose all components across ``budgets`` into atomic proposition chunks.

        :param budgets: Ordered list of historical budgets to chunk.

        :return: Immutable ``ChunkingResult`` with proposition chunks and LLM cost telemetry.
        """
        started_at = time.perf_counter()
        
        # Limits the number of concurrent call_llm calls running at the same time.
        semaphore = asyncio.Semaphore(self._max_concurrency)

        # One coroutine per component (_decompose_component): calls the LLM to split it into atomic proposition Chunks
        tasks = [
            self._decompose_component(semaphore, budget, component)
            for budget in budgets
            for component in budget.components
        ]
        
        # _decompose_component catches Exception for per-component fallback, so gather preserves order directly;
        # switch to asyncio.TaskGroup if tasks ever propagate errors and need sibling cancellation.
        results = await asyncio.gather(*tasks) if tasks else []

        chunks: list[Chunk] = []
        extra_cost_usd = 0.0
        for component_chunks, call_cost in results:
            chunks.extend(component_chunks)
            extra_cost_usd += call_cost

        return finalize_chunking_result(
            strategy=self.strategy_name,
            budgets_count=len(budgets),
            chunks=chunks,
            started_at=started_at,
            extra_api_calls=len(tasks),
            extra_cost_usd=round(extra_cost_usd, 6),
        )
