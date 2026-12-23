# src/aie_estimator/generation/rag/validation.py
"""
Post-generation checks for LLM-generated ``Estimate`` objects.

Checks two things after the LLM returns an ``Estimate``:
1. Citations: Every cited ``chunk_id`` actually exists in the retrieved chunks shown to the LLM.
2. Coherence: The estimate's fields do not contradict each other (internal consistency).
"""

# --- App modules ---
from aie_estimator.schemas.rag_estimation import Estimate, WorkModule
from aie_estimator.schemas.search import SearchResult


def validate_citations(estimate: Estimate, retrieved_chunks: list[SearchResult]) -> list[int]:
    """
    Return sorted cited ``chunk_id`` values that do not appear in ``retrieved_chunks``.

    :param estimate: Generated ``Estimate`` containing top-level and per-task citations.
    :param retrieved_chunks: Chunks actually supplied to the LLM in the assembled context.

    :return: Sorted list of fabricated ``chunk_id`` integers (empty when all citations are valid).
    """
    # Collect the identifiers of the chunks supplied to the LLM.
    valid_ids: set[int] = {chunk.chunk_id for chunk in retrieved_chunks}

    # Collect the chunk/source identifiers cited by modules
    cited_ids: set[int] = {citation.chunk_id for citation in estimate.sources}
    # Add the chunk/source identifiers cited by tasks in each module.
    for module in estimate.modules:
        for task in module.tasks:
            cited_ids.update(task.sources)

    # Set subtraction keeps citations absent from the retrieved chunks; sorted returns a list in ascending order.
    return sorted(cited_ids - valid_ids)


def check_coherence(estimate: Estimate) -> bool:
    """
    Check that the estimate's fields do not contradict each other (coherence).

    Coherence means the estimate's fields agree with one another:
    - When ``confidence == "insufficient"`` (not enough evidence to estimate): ``total_estimated_hours``
      and ``duration_weeks`` must be ``None``, ``modules`` and ``sources`` must be empty, and
      ``insufficient_context_explanation`` must be filled in.
    - When ``confidence`` is ``"high"``, ``"medium"``, or ``"low"``: ``total_estimated_hours`` must be
      ``> 0``, ``duration_weeks`` must be ``>= 1``, ``modules`` must have at least one entry,
      ``insufficient_context_explanation`` must be ``None``, and ``total_estimated_hours`` must equal
      the exact sum of all task hours.

    :param estimate: Generated ``Estimate`` to verify.

    :return: ``True`` when the estimate's confidence, totals, modules, and explanation agree.
    """
    if estimate.confidence == "insufficient":
        return (
            estimate.total_estimated_hours is None
            and estimate.duration_weeks is None
            and not estimate.modules
            and not estimate.sources
            and bool(estimate.insufficient_context_explanation and estimate.insufficient_context_explanation.strip())
        )

    task_hours_sum = sum(task.estimated_hours for module in estimate.modules for task in module.tasks)
    return (
        estimate.total_estimated_hours is not None
        and estimate.total_estimated_hours > 0
        and estimate.duration_weeks is not None
        and estimate.duration_weeks >= 1
        and bool(estimate.modules)
        and estimate.insufficient_context_explanation is None
        and estimate.total_estimated_hours == task_hours_sum
    )


def strip_fabricated_citations(estimate: Estimate, valid_ids: set[int]) -> tuple[Estimate, int]:
    """
    Return a new copy of ``estimate`` with any invented ``chunk_id`` values removed.

    Lowers ``confidence`` to ``"low"`` without modifying the input ``Estimate``,
    its ``WorkModule`` entries, or its ``TaskItem`` entries.

    :param estimate: Coherent ``Estimate`` whose citations need cleaning.
    :param valid_ids: Set of valid retrieved ``chunk_id`` integers.

    :return: Tuple of ``(cleaned_estimate, stripped_count)``.
    """
    kept_sources = [citation for citation in estimate.sources if citation.chunk_id in valid_ids]
    stripped_count = len(estimate.sources) - len(kept_sources)

    # Rebuild modules and tasks via model_copy so the caller's original Estimate remains untouched.
    updated_modules: list[WorkModule] = []
    for module in estimate.modules:
        updated_tasks = []
        for task in module.tasks:
            kept_task_sources = [chunk_id for chunk_id in task.sources if chunk_id in valid_ids]
            stripped_count += len(task.sources) - len(kept_task_sources)
            updated_tasks.append(task.model_copy(update={"sources": kept_task_sources}))
        updated_modules.append(module.model_copy(update={"tasks": updated_tasks}))

    sanitized = estimate.model_copy(
        update={
            "sources": kept_sources,
            "modules": updated_modules,
            "confidence": "low",
        }
    )
    return sanitized, stripped_count
