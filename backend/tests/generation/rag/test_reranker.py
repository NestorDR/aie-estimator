# tests/generation/rag/test_reranker.py
"""Offline unit tests for ``CrossEncoderReranker`` lazy loading, thread safety, and telemetry."""

# --- Python Standard Library ---
from concurrent.futures import ThreadPoolExecutor
import sys
import threading

# --- Third Party Libraries ---
import pytest
from structlog.testing import capture_logs

# --- App modules ---
from aie_estimator.generation.rag.reranker import CrossEncoderReranker
from aie_estimator.settings import DEFAULT_RERANKER_MODEL
from tests.conftest import install_fake_sentence_transformers


def test_cross_encoder_reranker_construction_and_empty_input_skip_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a CrossEncoderReranker instance and an unimportable sentence_transformers sentinel
    WHEN instantiated and called with an empty document list
    THEN model_name is exposed directly and score returns [] without importing sentence_transformers.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # type: ignore[arg-type]

    reranker = CrossEncoderReranker()
    assert reranker.model_name == DEFAULT_RERANKER_MODEL
    assert reranker.score("OAuth2 banking API", []) == []


def test_cross_encoder_reranker_loads_once_and_logs_without_raw_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN a patched sentence_transformers.CrossEncoder returning deterministic scores
    WHEN score is called twice with non-empty documents
    THEN the model loads once, returns float scores in input order, and emits PII-safe logs.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    loaded_models, recorded_batches = install_fake_sentence_transformers(
        monkeypatch,
        score_fn=lambda query, doc: 4.5 if "FHIR" in doc else -1.25,
    )
    reranker = CrossEncoderReranker(model_name="custom/cross-encoder")

    with capture_logs() as logs:
        first_scores = reranker.score("secret query text", ["HL7 FHIR R4 adapter", "secret restaurant doc"])
        second_scores = reranker.score("another query", ["plain budget"])

    assert loaded_models == ["custom/cross-encoder"]
    assert first_scores == pytest.approx([4.5, -1.25])
    assert all(isinstance(val, float) for val in first_scores)
    assert second_scores == pytest.approx([-1.25])
    assert recorded_batches == [
        [("secret query text", "HL7 FHIR R4 adapter"), ("secret query text", "secret restaurant doc")],
        [("another query", "plain budget")],
    ]

    load_logs = [entry for entry in logs if entry["event"] == "reranker_load_completed"]
    score_logs = [entry for entry in logs if entry["event"] == "reranker_score_completed"]
    assert len(load_logs) == 1
    assert load_logs[0]["model"] == "custom/cross-encoder"
    assert isinstance(load_logs[0]["load_ms"], int)
    assert len(score_logs) == 2
    assert score_logs[0]["model"] == "custom/cross-encoder"
    assert score_logs[0]["pairs"] == 2
    assert isinstance(score_logs[0]["score_ms"], int)

    serialized = str(logs)
    assert "secret query text" not in serialized
    assert "secret restaurant doc" not in serialized


def test_cross_encoder_reranker_loads_only_once_under_concurrent_threads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN multiple threads calling score concurrently on an uninitialized CrossEncoderReranker
    WHEN all threads contend on the first cold load
    THEN threading.Lock serializes initialization so CrossEncoder is constructed exactly once.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    loaded_models, _ = install_fake_sentence_transformers(
        monkeypatch,
        score_fn=lambda query, doc: 1.0,
        init_delay_seconds=0.05,
    )
    reranker = CrossEncoderReranker(model_name="concurrent/model")
    barrier = threading.Barrier(4)

    def _worker(idx: int) -> list[float]:
        barrier.wait()
        return reranker.score(f"query-{idx}", ["doc-a", "doc-b"])

    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(_worker, range(4)))

    assert loaded_models == ["concurrent/model"]
    assert results == [[1.0, 1.0]] * 4
