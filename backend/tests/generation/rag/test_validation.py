# tests/generation/rag/test_validation.py
"""Unit tests for grounded RAG citation validation, coherence checking, and immutable stripping."""

# --- Python Standard Library ---
from typing import Literal

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.generation.rag.validation import (
    check_coherence,
    strip_fabricated_citations,
    validate_citations,
)
from aie_estimator.schemas.rag_estimation import Estimate, SourceCitation, TaskItem, WorkModule
from aie_estimator.schemas.search import SearchResult


def _make_chunk(chunk_id: int) -> SearchResult:
    """
    Build a minimal ``SearchResult`` with the given ``chunk_id``.

    :param chunk_id: Chunk identifier assigned to the fixture.

    :return: Populated ``SearchResult`` fixture.
    """
    return SearchResult(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="budget_component",
        document_type="historical_budget",
        content="Auth module 40h",
        distance=0.2,
    )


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
                TaskItem(name="API", estimated_hours=60, sources=[10]),
                TaskItem(name="UI", estimated_hours=40, sources=[20]),
            ],
        )
    ]
    default_sources = [
        SourceCitation(source_id=10, relevance="high", used_for="Backend baseline"),
        SourceCitation(source_id=20, relevance="medium", used_for="Frontend baseline"),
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


def test_validate_citations_detects_top_level_and_task_level_fabricated_ids() -> None:
    """
    GIVEN an Estimate with valid and fabricated source IDs across top-level sources and module tasks
    WHEN validate_citations is called against retrieved chunks [10, 20]
    THEN sorted unique fabricated source_id values are returned.
    """
    estimate = _make_estimate(
        modules=[
            WorkModule(
                name="Core",
                tasks=[
                    TaskItem(name="API", estimated_hours=60, sources=[10, 999]),
                    TaskItem(name="UI", estimated_hours=40, sources=[500, 999]),
                ],
            )
        ],
        sources=[
            SourceCitation(source_id=10, relevance="high", used_for="API"),
            SourceCitation(source_id=300, relevance="low", used_for="Hallucinated"),
        ],
    )

    fabricated = validate_citations(estimate, [_make_chunk(10), _make_chunk(20)])

    assert fabricated == [300, 500, 999]
    assert validate_citations(_make_estimate(), [_make_chunk(10), _make_chunk(20)]) == []


@pytest.mark.parametrize(
    ("estimate", "expected"),
    [
        (_make_estimate(), True),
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
                sources=[SourceCitation(source_id=10, relevance="high", used_for="Unexpected citation")],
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
    THEN True is returned only when confidence mode and task hour summation invariants hold.

    :param estimate: Estimate instance under test.
    :param expected: Expected boolean coherence verdict.
    """
    assert check_coherence(estimate) is expected


def test_strip_fabricated_citations_is_immutable_and_downgrades_confidence() -> None:
    """
    GIVEN an Estimate with valid and fabricated citations across sources and tasks
    WHEN strip_fabricated_citations runs
    THEN fabricated citations are removed, confidence becomes 'low', exact stripped count is returned, and the input Estimate is not mutated.
    """
    original = _make_estimate(
        confidence="high",
        modules=[
            WorkModule(
                name="Core",
                tasks=[
                    TaskItem(name="API", estimated_hours=60, sources=[10, 999]),
                    TaskItem(name="UI", estimated_hours=40, sources=[888]),
                ],
            )
        ],
        sources=[
            SourceCitation(source_id=10, relevance="high", used_for="API"),
            SourceCitation(source_id=999, relevance="low", used_for="Fabricated"),
        ],
    )

    sanitized, stripped_count = strip_fabricated_citations(original, {10, 20})

    assert stripped_count == 3
    assert sanitized.confidence == "low"
    assert [c.source_id for c in sanitized.sources] == [10]
    assert sanitized.modules[0].tasks[0].sources == [10]
    assert sanitized.modules[0].tasks[1].sources == []

    # Input Estimate and its nested objects must remain completely unchanged.
    assert original.confidence == "high"
    assert [c.source_id for c in original.sources] == [10, 999]
    assert original.modules[0].tasks[0].sources == [10, 999]
    assert original.modules[0].tasks[1].sources == [888]
