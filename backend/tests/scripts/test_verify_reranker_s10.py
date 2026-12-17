# tests/scripts/test_verify_reranker_s10.py
"""Offline unit tests for the ``scripts/verify_reranker_s10.py`` pre-flight verification CLI."""

# --- Python Standard Library ---
from unittest.mock import patch

# --- Third Party Libraries ---
import pytest

# --- App modules ---
from aie_estimator.settings import Environment, Settings
from scripts import verify_reranker_s10
from tests.conftest import StubReranker, install_fake_sentence_transformers


def test_verify_reranker_s10_exits_zero_and_prints_scores_when_relevant_wins(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a reranker returning a strictly higher score for the relevant document
    WHEN scripts/verify_reranker_s10.py main() runs
    THEN exit code is 0, stdout prints model name and both scores, and stderr is empty.

    :param capsys: Pytest stdout/stderr capture fixture.
    """
    stub = StubReranker(model_name="cross-encoder/test-model", fixed_scores=[3.25, -0.75])
    settings = Settings(app_env=Environment.TEST, reranker_model="cross-encoder/test-model")

    with (
        patch.object(verify_reranker_s10, "Settings", return_value=settings),
        patch.object(verify_reranker_s10, "CrossEncoderReranker", return_value=stub),
    ):
        exit_code = verify_reranker_s10.main()

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "cross-encoder/test-model" in captured.out
    assert "3.2500" in captured.out
    assert "-0.7500" in captured.out


@pytest.mark.parametrize(
    "scores",
    [
        [-1.0, 2.0],
        [0.5, 0.5],
    ],
    ids=["relevant-lower", "equal-scores"],
)
def test_verify_reranker_s10_exits_two_when_relevant_does_not_outscore_irrelevant(
    scores: list[float],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a reranker returning relevant_score <= irrelevant_score
    WHEN scripts/verify_reranker_s10.py main() runs
    THEN exit code is 2, diagnostic details print to stderr, and stdout is empty.

    :param scores: Pair of ``[relevant_score, irrelevant_score]`` violating strict ordering.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    stub = StubReranker(model_name="cross-encoder/test-model", fixed_scores=scores)
    settings = Settings(app_env=Environment.TEST, reranker_model="cross-encoder/test-model")
    capsys.readouterr()

    with (
        patch.object(verify_reranker_s10, "Settings", return_value=settings),
        patch.object(verify_reranker_s10, "CrossEncoderReranker", return_value=stub),
    ):
        exit_code = verify_reranker_s10.main()

    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "cross-encoder/test-model" in captured.err
    assert "ranking check failed" in captured.err


@pytest.mark.parametrize(
    ("stub", "match_text"),
    [
        (StubReranker(model_name="broken/model", error=OSError("weights missing")), "weights missing"),
        (StubReranker(model_name="short/model", fixed_scores=[1.0]), "Expected 2 reranker scores"),
    ],
    ids=["load-or-score-exception", "unexpected-score-count"],
)
def test_verify_reranker_s10_exits_one_on_load_or_scoring_failure(
    stub: StubReranker,
    match_text: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a reranker raising an exception or returning an invalid score count
    WHEN scripts/verify_reranker_s10.py main() runs
    THEN exit code is 1, diagnostic details print to stderr, and stdout is empty.

    :param stub: Failing stub reranker.
    :param match_text: Substring expected in stderr diagnostics.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    settings = Settings(app_env=Environment.TEST, reranker_model=stub.model_name)
    capsys.readouterr()

    with (
        patch.object(verify_reranker_s10, "Settings", return_value=settings),
        patch.object(verify_reranker_s10, "CrossEncoderReranker", return_value=stub),
    ):
        exit_code = verify_reranker_s10.main()

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert match_text in captured.err


def test_verify_reranker_s10_uses_settings_model_when_reranker_not_injected(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN RERANKER_MODEL set in environment and an offline sentence_transformers stub
    WHEN scripts/verify_reranker_s10.py main() runs without mocking CrossEncoderReranker
    THEN Settings().reranker_model is passed to CrossEncoderReranker and exit code is 0.

    :param monkeypatch: Pytest monkeypatch fixture.
    :param capsys: Pytest stdout/stderr capture fixture.
    """
    loaded_models, _ = install_fake_sentence_transformers(
        monkeypatch,
        score_fn=lambda query, doc: 4.0 if "FHIR" in doc else -2.0,
    )
    monkeypatch.setenv("RERANKER_MODEL", "custom/offline-check-model")

    with patch.object(verify_reranker_s10, "Settings", return_value=Settings(app_env=Environment.TEST)):
        exit_code = verify_reranker_s10.main()

    captured = capsys.readouterr()
    assert exit_code == 0
    assert loaded_models == ["custom/offline-check-model"]
    assert "custom/offline-check-model" in captured.out
