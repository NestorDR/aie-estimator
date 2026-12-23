# tests/generation/rag/test_validation.py
"""Unit tests for grounded RAG citation verification and coherence checking."""

# --- Python Standard Library ---
from typing import Literal

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.rag.validation import check_coherence, verify_citations
from aie_estimator.schemas.rag_estimation import (
    Estimate,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)


def _source_ref(chunk_id: int, document_id: int = 1, evidence: str = "Baseline effort snippet") -> SourceReference:
    """
    Build a minimal ``SourceReference`` fixture for validation tests.

    :param chunk_id: Chunk identifier referenced by the task.
    :param document_id: Parent document identifier.
    :param evidence: Verbatim snippet attributed to the chunk.

    :return: Populated ``SourceReference`` instance.
    """
    return SourceReference(chunk_id=chunk_id, document_id=document_id, evidence=evidence)


def _make_estimate(
    *,
    confidence: Literal["high", "medium", "low", "insufficient"] = "high",
    total_estimated_hours: int | None = 100,
    duration_weeks: int | None = 3,
    modules: list[WorkModule] | None = None,
    sources: list[SourceCitation] | None = None,
    insufficient_context_explanation: str | None = None,
) -> Estimate:
    """
    Build an ``Estimate`` fixture for validation tests.

    :param confidence: Grounding confidence level.
    :param total_estimated_hours: Total effort hours, or ``None``.
    :param duration_weeks: Calendar duration in weeks, or ``None``.
    :param modules: Optional module list overriding default modules.
    :param sources: Optional citation list overriding default citations.
    :param insufficient_context_explanation: Optional explanation when insufficient.

    :return: Populated ``Estimate`` fixture.
    """
    default_modules = [
        WorkModule(
            name="Core",
            tasks=[
                TaskItem(
                    name="API",
                    estimated_hours=60,
                    grounded=True,
                    sources=[_source_ref(10)],
                ),
                TaskItem(
                    name="UI",
                    estimated_hours=40,
                    grounded=True,
                    sources=[_source_ref(20)],
                ),
            ],
        )
    ]
    default_sources = [
        SourceCitation(chunk_id=10, relevance="high", used_for="Backend baseline"),
        SourceCitation(chunk_id=20, relevance="medium", used_for="Frontend baseline"),
    ]
    return Estimate(
        total_estimated_hours=total_estimated_hours,
        duration_weeks=duration_weeks,
        modules=default_modules if modules is None else modules,
        sources=default_sources if sources is None else sources,
        confidence=confidence,
        reasoning="Grounded in retrieved chunks.",
        insufficient_context_explanation=insufficient_context_explanation,
    )


def test_verify_citations_reports_grounded_dangling_and_insufficient_lines() -> None:
    """
    GIVEN an Estimate with grounded, dangling (task-level and top-level), and insufficient lines
    WHEN verify_citations is called against retrieved chunks {10, 20}
    THEN CitationReport accurately classifies every line and aggregates verified and dangling chunk IDs.
    """
    estimate = _make_estimate(
        modules=[
            WorkModule(
                name="Core",
                tasks=[
                    TaskItem(
                        name="API",
                        estimated_hours=60,
                        grounded=True,
                        sources=[_source_ref(10), _source_ref(999)],
                    ),
                    TaskItem(
                        name="UI",
                        estimated_hours=40,
                        grounded=True,
                        sources=[_source_ref(20), _source_ref(20)],
                    ),
                    TaskItem(
                        name="Loyalty",
                        estimated_hours=None,
                        grounded=False,
                        sources=[],
                    ),
                ],
            )
        ],
        sources=[
            SourceCitation(chunk_id=10, relevance="high", used_for="API"),
            SourceCitation(chunk_id=300, relevance="low", used_for="Hallucinated"),
        ],
    )

    report = verify_citations(estimate, {10, 20})

    assert report.total_lines == 3
    assert report.grounded_lines == 1
    assert report.dangling_lines == 1
    assert report.insufficient_lines == 1
    assert report.verified_citations == [10, 20]
    assert report.dangling_citations == [300, 999]
    assert [line.status for line in report.lines] == ["dangling", "grounded", "insufficient"]
    assert report.lines[0].missing_chunk_ids == [999]
    assert report.lines[1].cited_chunk_ids == [20]
    assert report.lines[2].cited_chunk_ids == []


def test_verify_citations_detects_top_level_only_dangling_citation() -> None:
    """
    GIVEN an Estimate whose task lines are all grounded but top-level sources cite missing chunk 300
    WHEN verify_citations is called against {10, 20}
    THEN dangling_lines is 0 while dangling_citations contains [300].
    """
    estimate = _make_estimate(
        sources=[
            SourceCitation(chunk_id=10, relevance="high", used_for="API"),
            SourceCitation(chunk_id=300, relevance="low", used_for="Top-level fabrication"),
        ],
    )

    report = verify_citations(estimate, {10, 20})

    assert report.total_lines == 2
    assert report.grounded_lines == 2
    assert report.dangling_lines == 0
    assert report.dangling_citations == [300]
    assert report.verified_citations == [10, 20]


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (_make_estimate(), True),
        (
            _make_estimate(
                total_estimated_hours=60,
                modules=[
                    WorkModule(
                        name="Mixed",
                        tasks=[
                            TaskItem(
                                name="API",
                                estimated_hours=60,
                                grounded=True,
                                sources=[_source_ref(10)],
                            ),
                            TaskItem(
                                name="Loyalty",
                                estimated_hours=None,
                                grounded=False,
                                sources=[],
                            ),
                        ],
                    )
                ],
            ),
            True,
        ),
        (
            _make_estimate(
                confidence="low",
                total_estimated_hours=40,
                modules=[
                    WorkModule(
                        name="UngroundedOnly",
                        tasks=[
                            TaskItem(
                                name="Loyalty",
                                estimated_hours=None,
                                grounded=False,
                                sources=[],
                            ),
                        ],
                    )
                ],
            ),
            False,
        ),
        (
            _make_estimate(
                confidence="insufficient",
                total_estimated_hours=None,
                duration_weeks=None,
                modules=[],
                sources=[],
                insufficient_context_explanation="Missing relevant historical chunks.",
            ),
            True,
        ),
        (
            _make_estimate(
                confidence="insufficient",
                total_estimated_hours=40,
                duration_weeks=None,
                modules=[],
                sources=[],
                insufficient_context_explanation="Contradictory numeric total.",
            ),
            False,
        ),
        (
            _make_estimate(
                confidence="insufficient",
                total_estimated_hours=None,
                duration_weeks=2,
                modules=[],
                sources=[],
                insufficient_context_explanation="Contradictory duration.",
            ),
            False,
        ),
        (
            _make_estimate(
                confidence="insufficient",
                total_estimated_hours=None,
                duration_weeks=None,
                modules=[WorkModule(name="Unexpected", tasks=[])],
                sources=[],
                insufficient_context_explanation="Unexpected module.",
            ),
            False,
        ),
        (
            _make_estimate(
                confidence="insufficient",
                total_estimated_hours=None,
                duration_weeks=None,
                modules=[],
                sources=[SourceCitation(chunk_id=10, relevance="high", used_for="Unexpected citation")],
                insufficient_context_explanation="Unexpected sources.",
            ),
            False,
        ),
        (
            _make_estimate(
                confidence="insufficient",
                total_estimated_hours=None,
                duration_weeks=None,
                modules=[],
                sources=[],
                insufficient_context_explanation="",
            ),
            False,
        ),
        (_make_estimate(total_estimated_hours=90), False),
        (_make_estimate(total_estimated_hours=None), False),
        (_make_estimate(duration_weeks=None), False),
        (_make_estimate(modules=[]), False),
        (_make_estimate(insufficient_context_explanation="Should be null"), False),
    ],
    ids=[
        "valid_numeric",
        "valid_mixed_grounded_and_ungrounded",
        "all_ungrounded_non_insufficient_rejected",
        "valid_insufficient",
        "insufficient_with_hours",
        "insufficient_with_duration",
        "insufficient_with_modules",
        "insufficient_with_sources",
        "insufficient_without_explanation",
        "hours_sum_mismatch",
        "numeric_missing_total_hours",
        "numeric_missing_duration_weeks",
        "numeric_empty_modules",
        "numeric_with_insufficient_explanation",
    ],
)
def test_check_coherence_enforces_confidence_and_hour_sum_invariants(
    estimate: Estimate,
    expected: bool,
) -> None:
    """
    GIVEN coherent and incoherent Estimate instances
    WHEN check_coherence is called
    THEN True is returned only when confidence mode and grounded task hour summation invariants hold.

    :param estimate: Estimate instance under test.
    :param expected: Expected boolean coherence verdict.
    """
    assert check_coherence(estimate) is expected
