# tests/generation/rag/test_observability.py
"""Unit tests for RAG pipeline stage observability and request ID correlation helpers."""

# --- Python Standard Library ---
from unittest.mock import patch
from uuid import UUID

# --- Third Party Libraries ---
import pytest
import structlog
import structlog.testing

# --- App modules ---
from aie_estimator.generation.rag import observability
from aie_estimator.generation.rag.observability import get_current_request_id, log_stage
from tests.conftest import make_mock_tracer, span_attrs


def test_get_current_request_id_uses_contextvar_or_generates_uuid4() -> None:
    """
    GIVEN structlog contextvars with or without a bound request_id
    WHEN get_current_request_id is called
    THEN it returns the bound request_id when present or a valid UUIDv4 otherwise.
    """
    structlog.contextvars.unbind_contextvars("request_id")
    fallback_id = get_current_request_id()
    parsed = UUID(fallback_id)
    assert parsed.version == 4

    structlog.contextvars.bind_contextvars(request_id="req-xyz-789")
    try:
        assert get_current_request_id() == "req-xyz-789"
    finally:
        structlog.contextvars.unbind_contextvars("request_id")


def test_log_stage_success_emits_lifecycle_events_and_span() -> None:
    """
    GIVEN an active request_id and stage context attributes
    WHEN log_stage wraps a succeeding operation
    THEN rag_stage_started and rag_stage_completed are emitted with duration_ms and the OTel span is populated.
    """
    mock_tracer, mock_span = make_mock_tracer()

    with (
        patch.object(observability, "_TRACER", mock_tracer),
        structlog.testing.capture_logs() as captured_logs,
    ):
        with log_stage("retrieval", "req-123", mode="hybrid", k=5):
            pass

    mock_tracer.start_as_current_span.assert_called_once_with("rag.stage.retrieval")
    attrs = span_attrs(mock_span)
    assert attrs["rag.stage"] == "retrieval"
    assert attrs["request.id"] == "req-123"
    assert isinstance(attrs["rag.stage.duration_ms"], int)
    assert attrs["rag.stage.duration_ms"] >= 0

    started = next(entry for entry in captured_logs if entry["event"] == "rag_stage_started")
    assert started["stage"] == "retrieval"
    assert started["request_id"] == "req-123"
    assert started["mode"] == "hybrid"
    assert started["k"] == 5

    completed = next(entry for entry in captured_logs if entry["event"] == "rag_stage_completed")
    assert completed["stage"] == "retrieval"
    assert completed["request_id"] == "req-123"
    assert isinstance(completed["duration_ms"], int)
    assert completed["duration_ms"] >= 0


def test_log_stage_failure_emits_failed_event_records_exception_and_reraises() -> None:
    """
    GIVEN a stage block that raises an exception containing sensitive transcript text
    WHEN log_stage exits via exception
    THEN rag_stage_failed logs only error_type (not raw message), records the exception on the span, and re-raises.
    """
    mock_tracer, mock_span = make_mock_tracer()

    with (
        patch.object(observability, "_TRACER", mock_tracer),
        structlog.testing.capture_logs() as captured_logs,
    ):
        with pytest.raises(RuntimeError, match=r"upstream failure"):
            with log_stage("generation", "req-456", model="reasoner-fast"):
                raise RuntimeError("upstream failure echoing secret client alice@acme.test")

    mock_span.record_exception.assert_called_once()
    failed = next(entry for entry in captured_logs if entry["event"] == "rag_stage_failed")
    assert failed["stage"] == "generation"
    assert failed["request_id"] == "req-456"
    assert failed["error_type"] == "RuntimeError"
    assert isinstance(failed["duration_ms"], int)
    assert failed["duration_ms"] >= 0
    assert "alice@acme.test" not in str(captured_logs)
