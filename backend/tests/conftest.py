# tests/conftest.py

# --- Python Standard Library ---
import asyncio
from collections.abc import Callable, Generator
import io
import sys
import threading
import time
from types import ModuleType
from typing import Any
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from anthropic import AsyncAnthropic
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import AsyncOpenAI
from pypdf import PdfWriter
import pytest

# --- App modules ---
from aie_estimator.dependencies import (
    get_anthropic_client as get_rag_anthropic_client,
    get_openai_client as get_rag_openai_client,
    get_session_store,
)
from aie_estimator.foundation.guardrails.input import get_moderation_client
from aie_estimator.foundation.persistence.repositories.vector_store import (
    EMBEDDING_DIMENSIONS,
    ChunkMatch,
    VectorStoreRepository,
)
from aie_estimator.model_catalog import get_model_catalog
from aie_estimator.server import create_app
from aie_estimator.generation.cag import get_exact_cache, get_semantic_cache
from aie_estimator.foundation.llm.litellm_provider import get_litellm_router
from aie_estimator.foundation.llm.native_providers import get_anthropic_client, get_openai_client
from aie_estimator.settings import get_settings
from aie_estimator.utils.constants import DEFAULT_GPT_LLM


def _clear_all_caches() -> None:
    """Clear all application @lru_cache singletons between tests."""
    get_settings.cache_clear()
    get_openai_client.cache_clear()
    get_anthropic_client.cache_clear()
    get_litellm_router.cache_clear()
    get_model_catalog.cache_clear()
    get_exact_cache.cache_clear()
    get_semantic_cache.cache_clear()
    get_moderation_client.cache_clear()
    get_rag_openai_client.cache_clear()
    get_rag_anthropic_client.cache_clear()
    get_session_store.cache_clear()


@pytest.fixture(autouse=True)
def clean_settings_cache() -> Generator[None, None, None]:
    """
    Ensure the settings lru_cache, cached LLM clients, and estimation cache are cleared before and after each test.

    :return: None.
    """
    _clear_all_caches()
    yield
    _clear_all_caches()


@pytest.fixture(autouse=True)
def auto_sync_settings_on_env_mutation(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """
    Wrap monkeypatch.setenv and monkeypatch.delenv to automatically flush settings and dependent singletons.

    :param monkeypatch: Pytest MonkeyPatch fixture.
    :return: None.
    """
    original_setenv = monkeypatch.setenv
    original_delenv = monkeypatch.delenv

    def _wrapped_setenv(name: str, value: str, prepend: str | None = None) -> None:
        original_setenv(name, value, prepend=prepend)
        _clear_all_caches()

    def _wrapped_delenv(name: str, raising: bool = True) -> None:
        original_delenv(name, raising=raising)
        _clear_all_caches()

    monkeypatch.setenv = _wrapped_setenv
    monkeypatch.delenv = _wrapped_delenv
    yield


@pytest.fixture(autouse=True)
def default_tiered_cache_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Default Tier 1 exact cache and Tier 2 semantic cache to disconnected/miss states.

    Prevents unintended physical Redis socket communication or external embedding
    calls during service and router testing.

    :param monkeypatch: Pytest monkeypatch fixture.
    """
    mock_exact = AsyncMock()
    mock_exact.get = AsyncMock(return_value=None)
    mock_exact.set = AsyncMock(return_value=None)
    mock_exact.close = AsyncMock(return_value=None)

    mock_semantic = AsyncMock()
    mock_semantic.lookup = AsyncMock(return_value=None)
    mock_semantic.store = AsyncMock(return_value=None)
    mock_semantic.initialize_index = AsyncMock(return_value=None)
    mock_semantic.close = AsyncMock(return_value=None)

    monkeypatch.setattr(
        "aie_estimator.generation.cag.exact.get_exact_cache",
        lambda: mock_exact,
    )
    monkeypatch.setattr(
        "aie_estimator.generation.cag.semantic.get_semantic_cache",
        lambda: mock_semantic,
    )
    monkeypatch.setattr(
        "aie_estimator.generation.cag.get_exact_cache",
        lambda: mock_exact,
    )
    monkeypatch.setattr(
        "aie_estimator.generation.cag.get_semantic_cache",
        lambda: mock_semantic,
    )
    monkeypatch.setattr(
        "aie_estimator.server.get_exact_cache",
        lambda: mock_exact,
    )
    monkeypatch.setattr(
        "aie_estimator.server.get_semantic_cache",
        lambda: mock_semantic,
    )
    monkeypatch.setattr(
        "aie_estimator.dependencies.estimations_dependencies.get_exact_cache",
        lambda: mock_exact,
    )
    monkeypatch.setattr(
        "aie_estimator.dependencies.estimations_dependencies._get_semantic_cache",
        lambda: mock_semantic,
    )


@pytest.fixture
def app(monkeypatch: pytest.MonkeyPatch) -> Generator[FastAPI, None, None]:
    """
    Instantiate the FastAPI application via create_app and clear dependency overrides on teardown.

    Neutralizes semantic cache index initialization to eliminate socket connection
    timeouts during offline testing.

    :param monkeypatch: Pytest monkeypatch fixture.
    :return: Configured FastAPI application instance.
    """
    monkeypatch.setattr(
        "aie_estimator.generation.cag.semantic.EstimationSemanticCache.initialize_index",
        AsyncMock(return_value=None),
    )
    test_app = create_app()
    yield test_app
    # Teardown: ensure dependency overrides do not leak across test cases
    test_app.dependency_overrides.clear()


@pytest.fixture(scope="session")
def anyio_backend() -> str | tuple[str, dict[str, Any]]:
    """
    Configure anyio to use SelectorEventLoop on Windows for psycopg async compatibility.

    :return: AnyIO backend configuration string or (backend, options) tuple.
    """
    if sys.platform == "win32":
        return ("asyncio", {"loop_factory": asyncio.SelectorEventLoop})
    return "asyncio"


@pytest.fixture
def client(app: FastAPI) -> Generator[TestClient, None, None]:
    """
    Provide a TestClient managing the application lifespan context.

    :param app: The FastAPI application fixture.
    :return: Active TestClient instance.
    """
    backend_options = {"loop_factory": asyncio.SelectorEventLoop} if sys.platform == "win32" else None
    with TestClient(app, backend_options=backend_options) as test_client:
        yield test_client


@pytest.fixture
def sample_transcription() -> str:
    """
    Provide a representative meeting transcript for estimation testing.

    :return: Multi-line sample transcript string.
    """
    return (
        "Client: We need a customer onboarding portal with auth, document upload, and admin review.\n"
        "Team: We will implement standard OAuth2 and an S3-compatible document pipeline.\n"
        "Client: Launch target is within 4 weeks."
    )


@pytest.fixture
def make_estimation_result() -> Callable[..., dict[str, Any]]:
    """
    Provide a factory fixture generating valid LLM estimation result dictionaries with overrides.

    :return: Factory function returning an estimation result dictionary.
    """

    def _factory(**overrides: Any) -> dict[str, Any]:
        result_payload = overrides.get("result") or {
            "summary": "Full-stack web application delivery breakdown.",
            "confidence_pct": 85,
            "phases": [
                {
                    "name": "Design & Architecture",
                    "duration_weeks": 2,
                    "cost_eur": 5000,
                    "summary": "Technical architecture specification and UX wireframes.",
                },
                {
                    "name": "Core Implementation",
                    "duration_weeks": 6,
                    "cost_eur": 15000,
                    "summary": "Frontend, backend services, database schema, and test automation.",
                },
            ],
            "milestones": [],
            "team_composition": {"developers": 2, "designers": 1, "qa_engineers": 0, "tech_lead": True},
            "blockers": [],
            "total_duration_weeks": 8,
            "total_cost_eur": 20000,
        }
        return {
            "result": result_payload,
            "tier": "pm",
            "tier_rule": "default",
            "prompt_version": "v3",
            "cached": False,
            "model": DEFAULT_GPT_LLM,
            "provider": "openai",
            "finish_reason": "stop",
            "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            "latency_ms": 250,
            "cost_usd": None,
            **overrides,
        }

    return _factory


def make_search_doubles(
    *,
    matches: list[ChunkMatch] | None = None,
    filtered_candidates: int | None = None,
    embed_error: Exception | None = None,
    search_error: Exception | None = None,
) -> tuple[MagicMock, MagicMock]:
    """
    Build mocked embedder and vector repository collaborators for search router tests.

    :param matches: Optional ``ChunkMatch`` items returned by repository search methods.
    :param filtered_candidates: Optional pre-threshold cardinality returned alongside ``matches``.
    :param embed_error: Optional exception raised by ``embed_one``.
    :param search_error: Optional exception raised by repository search methods.

    :return: Tuple of mocked ``(embedder, repository)``.
    """
    resolved_matches = [] if matches is None else matches
    embedder = MagicMock()
    embedder.embed_one = AsyncMock(
        return_value=[0.1] * EMBEDDING_DIMENSIONS,
        side_effect=embed_error,
    )
    repository = MagicMock(spec=VectorStoreRepository)
    repository.search_by_cosine_distance = AsyncMock(
        return_value=(resolved_matches, filtered_candidates),
        side_effect=search_error,
    )
    repository.search_hybrid = AsyncMock(
        return_value=(resolved_matches, filtered_candidates),
        side_effect=search_error,
    )
    return embedder, repository


class StubReranker:
    """Deterministic offline ``Reranker`` stub recording calls and scoring candidate documents."""

    def __init__(
        self,
        *,
        scores_by_substring: dict[str, float] | None = None,
        default_score: float = 0.0,
        model_name: str = "stub/cross-encoder",
        fixed_scores: list[float] | None = None,
        error: Exception | None = None,
    ) -> None:
        """
        Configure substring-based or fixed scores for offline retriever and router tests.

        :param scores_by_substring: Mapping from document text substring to deterministic float score.
        :param default_score: Fallback score when no substring matches.
        :param model_name: Exposed model identifier matching ``CrossEncoderReranker.model_name``.
        :param fixed_scores: Optional explicit score list returned verbatim.
        :param error: Optional exception raised when ``score`` is invoked.
        """
        self.model_name = model_name
        self._scores_by_substring = scores_by_substring or {}
        self._default_score = default_score
        self._fixed_scores = fixed_scores
        self._error = error
        self.calls: list[tuple[str, list[str]]] = []

    def score(self, query: str, documents: list[str]) -> list[float]:
        """
        Record inputs and return deterministic float scores for ``documents``.

        :param query: Search query text.
        :param documents: Candidate document strings.

        :return: Float scores aligned with ``documents``.
        :raises Exception: Configured test failure when ``error`` is set.
        """
        self.calls.append((query, list(documents)))
        if self._error is not None:
            raise self._error
        if self._fixed_scores is not None:
            return list(self._fixed_scores)
        return [
            float(
                next(
                    (val for needle, val in self._scores_by_substring.items() if needle in doc),
                    self._default_score,
                )
            )
            for doc in documents
        ]


def install_fake_sentence_transformers(
    monkeypatch: pytest.MonkeyPatch,
    *,
    score_fn: Any = None,
    init_delay_seconds: float = 0.0,
) -> tuple[list[str], list[list[tuple[str, str]]]]:
    """
    Register an offline stub ``sentence_transformers`` module in ``sys.modules``.

    :param monkeypatch: Pytest monkeypatch fixture.
    :param score_fn: Optional callable computing scores from ``(query, document)`` pairs.
    :param init_delay_seconds: Optional sleep simulating model weight loading latency.

    :return: Tuple of ``(loaded_models, recorded_predict_batches)`` trackers.
    """
    loaded_models: list[str] = []
    recorded_batches: list[list[tuple[str, str]]] = []
    tracker_lock = threading.Lock()

    class _FakeCrossEncoder:
        """Minimal offline stand-in for ``sentence_transformers.CrossEncoder``."""

        def __init__(self, model_name: str) -> None:
            if init_delay_seconds > 0:
                time.sleep(init_delay_seconds)
            with tracker_lock:
                loaded_models.append(model_name)

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            with tracker_lock:
                recorded_batches.append(list(pairs))
            if score_fn is not None:
                return [float(score_fn(query, doc)) for query, doc in pairs]
            return [float(len(doc)) for _, doc in pairs]

    fake_module = ModuleType("sentence_transformers")
    fake_module.CrossEncoder = _FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_module)
    return loaded_models, recorded_batches


def make_mock_tracer() -> tuple[MagicMock, MagicMock]:
    """
    Build a mocked OTel (OpenTelemetry) tracer and span pair for inspecting span attributes.

    :return: Tuple of ``(mock_tracer, mock_span)``.
    """
    mock_span = MagicMock()
    mock_tracer = MagicMock()
    mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span
    mock_tracer.start_as_current_span.return_value.__exit__.return_value = False
    return mock_tracer, mock_span


def span_attrs(mock_span: MagicMock) -> dict[str, Any]:
    """
    Extract recorded ``span.set_attribute(key, value)`` calls into a plain dictionary.

    :param mock_span: Mocked OpenTelemetry span instance.

    :return: Mapping of attribute keys to recorded values.
    """
    return {call.args[0]: call.args[1] for call in mock_span.set_attribute.call_args_list}


def build_pdf_bytes(text: str | None = None) -> bytes:
    """
    Build a minimal valid in-memory PDF payload with optional selectable ASCII text.

    :param text: Optional ASCII text to embed on the first page; None creates a blank page.

    :return: Raw PDF bytes.
    """
    if text is None:
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        buffer = io.BytesIO()
        writer.write(buffer)
        return buffer.getvalue()

    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(len(output))
        output.extend(obj)

    xref_pos = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(output)


@pytest.fixture
def mock_async_openai_client() -> MagicMock:
    """
    Provide a reusable MagicMock fixture typed to AsyncOpenAI for Instructor compatibility.

    :return: Mocked AsyncOpenAI client instance.
    """
    client = MagicMock(spec=AsyncOpenAI)
    client.chat = MagicMock()
    client.chat.completions = MagicMock()
    client.embeddings = AsyncMock()
    return client


@pytest.fixture
def mock_async_anthropic_client() -> MagicMock:
    """
    Provide a reusable MagicMock fixture typed to AsyncAnthropic for Instructor compatibility.

    :return: Mocked AsyncAnthropic client instance.
    """
    client = MagicMock(spec=AsyncAnthropic)
    client.messages = MagicMock()
    return client


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Register the opt-in ``--live-db`` CLI flag for live PostgreSQL integration tests.

    :param parser: Pytest CLI option parser.
    """
    parser.addoption(
        "--live-db",
        action="store_true",
        default=False,
        help="Run @pytest.mark.live_db integration tests against a live PostgreSQL instance.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """
    Skip ``live_db`` tests by default so the offline suite runs without a live database.

    :param config: Active pytest configuration.
    :param items: Collected test items.
    """
    if config.getoption("--live-db"):
        return
    # Attach skip at collection time so default `pytest` runs stay offline without `-m` filter flags.
    skip_live_db = pytest.mark.skip(reason="requires --live-db and a running PostgreSQL instance")
    for item in items:
        if "live_db" in item.keywords:
            item.add_marker(skip_live_db)
