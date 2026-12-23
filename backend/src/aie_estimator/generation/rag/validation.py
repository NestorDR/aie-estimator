# src/aie_estimator/generation/rag/validation.py
"""
Post-generation checks for LLM-generated ``Estimate`` objects.

Checks two things after the LLM returns an ``Estimate``:
1. Citations (``verify_citations``): Audits every task line and top-level reference against
   the retrieved chunk IDs shown to the LLM, returning a structured ``CitationReport`` without
   stripping or hiding dangling citations.
2. Coherence (``check_coherence``): Confirms that confidence level, totals, modules, and
   grounded-task hour sums do not contradict each other.
"""

# --- App modules ---
from aie_estimator.schemas.rag_estimation import (
    CitationReport,
    Estimate,
    LineCitation,
    LineCitationStatus,
)


def verify_citations(estimate: Estimate, retrieved_chunk_ids: set[int]) -> CitationReport:
    """
    Audit all task-line and top-level citations in ``estimate`` against ``retrieved_chunk_ids``.

    Every task line is classified as ``"insufficient"`` when ``grounded`` is ``False``,
    ``"dangling"`` when any cited ``chunk_id`` is missing from ``retrieved_chunk_ids``, or
    ``"grounded"`` when every cited ``chunk_id`` exists in ``retrieved_chunk_ids``.
    Top-level ``estimate.sources`` entries are audited into ``verified_citations`` and
    ``dangling_citations`` as well so fabricated global citations cannot go unreported.

    :param estimate: Generated ``Estimate`` containing module tasks and top-level sources.
    :param retrieved_chunk_ids: Set of valid ``chunk_id`` integers supplied to the LLM.

    :return: Structured ``CitationReport`` summarizing line statuses and cited chunk IDs.
    """
    lines: list[LineCitation] = []

    # Chunk IDs cited by the estimate that exist in the retrieved context.
    verified_ids: set[int] = set()

    # Chunk IDs cited by the estimate that were never retrieved.
    dangling_ids: set[int] = set()

    # Number of lines per state included in the final CitationReport.
    grounded_lines: int = 0
    dangling_lines: int = 0
    insufficient_lines: int = 0

    for module in estimate.modules:
        for task in module.tasks:
            # Ungrounded task lines cannot support any citation.
            if not task.grounded:
                insufficient_lines += 1
                lines.append(
                    LineCitation(
                        module_name=module.name,
                        task_name=task.name,
                        status="insufficient",
                        cited_chunk_ids=[],
                        missing_chunk_ids=[],
                    )
                )
                continue

            # Deduplicate cited chunk IDs while preserving their first-seen order.
            cited_ids = list(dict.fromkeys(ref.chunk_id for ref in task.sources))
            cited_set = set(cited_ids)

            # Chunk IDs cited on this line but not retrieved.
            missing_set = cited_set - retrieved_chunk_ids
            missing_ids = sorted(missing_set)

            # Track citation status across the whole report.
            verified_ids.update(cited_set & retrieved_chunk_ids)
            dangling_ids.update(missing_set)

            # A line is dangling if at least one cited chunk was not retrieved.
            if missing_ids:
                dangling_lines += 1
                status: LineCitationStatus = "dangling"
            else:
                grounded_lines += 1
                status = "grounded"

            lines.append(
                LineCitation(
                    module_name=module.name,
                    task_name=task.name,
                    status=status,
                    cited_chunk_ids=cited_ids,
                    missing_chunk_ids=missing_ids,
                )
            )

    # Audit top-level global references too, so dangling citations cannot hide
    # outside task lines.
    global_ids = {citation.chunk_id for citation in estimate.sources}
    verified_ids.update(global_ids & retrieved_chunk_ids)
    dangling_ids.update(global_ids - retrieved_chunk_ids)

    return CitationReport(
        total_lines=len(lines),
        grounded_lines=grounded_lines,
        dangling_lines=dangling_lines,
        insufficient_lines=insufficient_lines,
        verified_citations=sorted(verified_ids),
        dangling_citations=sorted(dangling_ids),
        lines=lines,
    )


def check_coherence(estimate: Estimate) -> bool:
    """
    Check that the estimate's fields do not contradict each other (coherence).

    Coherence means the estimate's fields agree with one another:
    - When ``confidence == "insufficient"`` (not enough evidence to estimate): ``total_estimated_hours``
      and ``duration_weeks`` must be ``None``, ``modules`` and ``sources`` must be empty, and
      ``insufficient_context_explanation`` must be filled in.
    - When ``confidence`` is ``"high"``, ``"medium"``, or ``"low"``: ``total_estimated_hours`` and
      ``duration_weeks`` must be present (``>= 1`` enforced by the schema), ``modules`` must have at
      least one entry, ``insufficient_context_explanation`` must be ``None``, and
      ``total_estimated_hours`` must equal the exact sum of non-null grounded task hours (``> 0``).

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

    # TaskItem guarantees that estimated_hours is non-null if and only if grounded is True.
    grounded_hours_sum = sum(
        task.estimated_hours
        for module in estimate.modules
        for task in module.tasks
        if task.estimated_hours is not None
    )
    return (
        estimate.total_estimated_hours is not None
        and grounded_hours_sum > 0
        and estimate.duration_weeks is not None
        and bool(estimate.modules)
        and estimate.insufficient_context_explanation is None
        and estimate.total_estimated_hours == grounded_hours_sum
    )
