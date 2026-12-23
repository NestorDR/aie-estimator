# tests/scripts/test_verify_citations_s11.py
"""
Unit tests for ``scripts/verify_citations_s11.py``.

Verifies live delegation to ``RagEstimator.estimate_from_transcript_with_details``
with mocked DB/LLM collaborators, ``--output`` file persistence, clean handling when
``citation_report`` is ``None``, and CLI failure paths.
"""

# --- Python Standard Library ---
import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
from pydantic import SecretStr
import pytest

# --- App modules ---
from aie_estimator.schemas.rag_estimation import (
    CitationReport,
    Estimate,
    LineCitation,
    RagEstimationResult,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)
from scripts import verify_citations_s11


def _make_live_result(*, with_report: bool) -> RagEstimationResult:
    """
    Build a deterministic ``RagEstimationResult`` for mocked live verification runs.

    :param with_report: Whether to populate a grounded ``CitationReport`` or simulate an insufficient short-circuit.

    :return: Populated ``RagEstimationResult`` fixture.
    """
    if not with_report:
        return RagEstimationResult(
            estimate=Estimate(
                total_estimated_hours=None,
                duration_weeks=None,
                modules=[],
                sources=[],
                assumptions=[],
                confidence="insufficient",
                reasoning="No historical budgets crossed the relevance threshold.",
                insufficient_context_explanation="Missing matching historical budgets.",
            ),
            kept_chunks=[],
            citation_report=None,
        )

    estimate = Estimate(
        total_estimated_hours=40,
        duration_weeks=2,
        modules=[
            WorkModule(
                name="Auth",
                tasks=[
                    TaskItem(
                        name="OAuth2 setup",
                        estimated_hours=40,
                        grounded=True,
                        sources=[SourceReference(chunk_id=7, document_id=2, evidence="OAuth2 setup: 40h")],
                    )
                ],
            )
        ],
        sources=[SourceCitation(chunk_id=7, relevance="high", used_for="OAuth2 baseline")],
        assumptions=[],
        confidence="high",
        reasoning="Grounded in chunk 7.",
        insufficient_context_explanation=None,
    )
    report = CitationReport(
        total_lines=1,
        grounded_lines=1,
        dangling_lines=0,
        insufficient_lines=0,
        verified_citations=[7],
        dangling_citations=[],
        lines=[
            LineCitation(
                module_name="Auth",
                task_name="OAuth2 setup",
                status="grounded",
                cited_chunk_ids=[7],
                missing_chunk_ids=[],
            )
        ],
    )
    return RagEstimationResult(estimate=estimate, kept_chunks=[], citation_report=report)


@pytest.mark.parametrize(
    ("with_report", "expected_snippet"),
    [
        (True, "verified_citations=[7]"),
        (False, "citation_report=None"),
    ],
    ids=["live-with-citation-report", "live-insufficient-null-report"],
)
def test_main_delegates_to_estimator_with_details_and_writes_output(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    with_report: bool,
    expected_snippet: str,
) -> None:
    """
    GIVEN a valid transcript and mocked ``RagEstimator.estimate_from_transcript_with_details``
    WHEN ``verify_citations_s11.main`` executes
    THEN it prints the citation verification report (handling ``citation_report=None`` cleanly) and persists ``--output``.

    :param tmp_path: Temporary directory fixture.
    :param capsys: Pytest stdout/stderr capture fixture.
    :param with_report: Whether the mocked estimator returns a ``CitationReport`` or ``None``.
    :param expected_snippet: Substring expected in the formatted output.
    """
    transcript_path = tmp_path / "sample.txt"
    transcript_path.write_text("Client wants OAuth2 SSO.", encoding="utf-8")
    output_path = tmp_path / "evidence" / "citations_live.txt"

    mock_settings = MagicMock()
    mock_settings.openai_api_key = SecretStr("sk-test-key")

    mock_openai_ctx = AsyncMock()
    mock_openai_ctx.__aenter__.return_value = MagicMock()
    mock_openai_ctx.__aexit__.return_value = False

    mock_estimator = MagicMock()
    mock_estimator.estimate_from_transcript_with_details = AsyncMock(
        return_value=_make_live_result(with_report=with_report)
    )

    with (
        patch.object(verify_citations_s11, "get_settings", return_value=mock_settings),
        patch.object(verify_citations_s11, "open_pool", new_callable=AsyncMock, return_value=MagicMock()),
        patch.object(verify_citations_s11, "close_pool", new_callable=AsyncMock),
        patch.object(verify_citations_s11, "AsyncOpenAI", return_value=mock_openai_ctx),
        patch.object(verify_citations_s11, "CrossEncoderReranker"),
        patch.object(verify_citations_s11, "RagEstimator", return_value=mock_estimator),
    ):
        exit_code = verify_citations_s11.main(
            ["--transcript", str(transcript_path), "--output", str(output_path)]
        )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "=== Citation Verification ===" in captured.out
    assert expected_snippet in captured.out
    assert output_path.read_text(encoding="utf-8") == captured.out
    mock_estimator.estimate_from_transcript_with_details.assert_awaited_once_with("Client wants OAuth2 SSO.")


def test_main_fails_when_transcript_missing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a missing transcript path
    WHEN ``verify_citations_s11.main`` runs
    THEN exit code is 1 and stderr reports the missing file.

    :param tmp_path: Temporary directory fixture.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    missing = tmp_path / "missing.txt"
    exit_code = verify_citations_s11.main(["--transcript", str(missing)])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "transcript file not found" in captured.err


def test_run_live_fails_when_openai_key_missing(capsys: pytest.CaptureFixture[str]) -> None:
    """
    GIVEN settings without ``OPENAI_API_KEY``
    WHEN ``_run_live`` executes
    THEN exit code is 1 and stderr explains that ``OPENAI_API_KEY`` is required.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    mock_settings = MagicMock()
    mock_settings.openai_api_key = None

    with patch.object(verify_citations_s11, "get_settings", return_value=mock_settings):
        exit_code, report_text = asyncio.run(verify_citations_s11._run_live("Need an estimate."))

    captured = capsys.readouterr()
    assert exit_code == 1
    assert report_text == ""
    assert "OPENAI_API_KEY is required" in captured.err
