# src/aie_estimator/generation/rag/observability.py
"""
Correlated stage-level structured logging and OTel (OpenTelemetry) tracing for the RAG pipeline.

Wraps each pipeline stage (``reformulation``, ``retrieval``, ``context_assembly``,
``generation``, ``validation``) in a child span and emits lifecycle events carrying
only ``request_id``, latency, and safe metadata—never raw transcripts or queries, keeping
telemetry free of PII (Personally Identifiable Information).
"""

# --- Python Standard Library ---
from collections.abc import Iterator
from contextlib import contextmanager
import time
from typing import Any, Final
from uuid import uuid4

# --- Third Party Libraries ---
from opentelemetry import trace
import structlog

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger(__name__)
_TRACER: Final[trace.Tracer] = trace.get_tracer(__name__)


def get_current_request_id() -> str:
    """
    Read the active HTTP ``request_id`` from structlog contextvars or generate a UUIDv4 fallback.

    CLI scripts and direct service callers run outside HTTP middleware, so generating a new
    UUIDv4 (Universally Unique Identifier version 4) fallback when no request ID is bound
    keeps stage correlation identifiers consistent everywhere.

    :return: Active correlation identifier string.
    """
    request_id = structlog.contextvars.get_contextvars().get("request_id")
    if isinstance(request_id, str) and request_id:
        return request_id
    return str(uuid4())


@contextmanager
def log_stage(stage: str, request_id: str, **context: Any) -> Iterator[None]:
    """
    Emit stage lifecycle events and record an OTel child span for one RAG stage.

    Emits ``rag_stage_started`` on entry and either ``rag_stage_completed`` or
    ``rag_stage_failed`` with elapsed ``duration_ms`` on exit. Only ``error_type`` (never
    the raw exception message) is logged on failure so upstream errors echoing client
    transcripts cannot leak PII.

    :param stage: Logical RAG pipeline stage name (for example, ``"retrieval"``).
    :param request_id: Correlation identifier tying the stage to the enclosing request.
    :param context: Additional non-PII structured attributes attached to lifecycle logs.

    :return: Context manager yielding control to the wrapped stage block.
    :raises Exception: Re-raises any exception raised inside the wrapped stage block.
    """
    with _TRACER.start_as_current_span(f"rag.stage.{stage}") as span:
        span.set_attribute("rag.stage", stage)
        span.set_attribute("request.id", request_id)
        log.info("rag_stage_started", stage=stage, request_id=request_id, **context)
        start_time = time.perf_counter()
        try:
            yield
        except Exception as e:
            duration_ms = int((time.perf_counter() - start_time) * 1000)
            span.record_exception(e)
            log.error(
                "rag_stage_failed",
                stage=stage,
                request_id=request_id,
                duration_ms=duration_ms,
                error_type=type(e).__name__,
                **context,
            )
            raise

        duration_ms = int((time.perf_counter() - start_time) * 1000)
        span.set_attribute("rag.stage.duration_ms", duration_ms)
        log.info(
            "rag_stage_completed",
            stage=stage,
            request_id=request_id,
            duration_ms=duration_ms,
            **context,
        )
