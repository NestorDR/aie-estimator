# tests/generation/rag/test_rag_estimator.py
"""Unit tests for ``RagEstimator`` 5-stage orchestration, short-circuiting, retries, idempotency, and error handling."""

# --- Python Standard Library ---
from typing import Any, Final
from unittest.mock import AsyncMock, MagicMock, patch

# --- Third Party Libraries ---
import pytest
import structlog.testing

# --- App modules ---
from aie_estimator.domain.exceptions import LLMProviderError
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.generation.rag.estimator import RagEstimator, RagGenerationError
from aie_estimator.generation.rag.idempotency import IdempotencyConflictError, IdempotencyStore
from aie_estimator.generation.rag.query_reformulator import QueryReformulator
from aie_estimator.generation.rag.retriever import SemanticRetriever
from aie_estimator.schemas.query_reformulation import EstimationQuery, ReformulationResult
from aie_estimator.schemas.rag_estimation import (
    Assumption,
    CitationReport,
    Estimate,
    RagEstimationResult,
    SourceCitation,
    SourceReference,
    TaskItem,
    WorkModule,
)
from aie_estimator.schemas.search import SearchFilters, SearchResponse, SearchResult

_CALL_LLM_TARGET: Final[str] = "aie_estimator.generation.rag.estimator.call_llm"


def _make_llm_response(
    result: Any,
    *,
    model: str = "gpt-5-mini",
    cost_usd: float | None = 0.0012,
) -> dict[str, Any]:
    """
    Build a standardized provider response dictionary matching ``call_llm`` output.

    :param result: Structured payload returned by the mocked LLM.
    :param model: Provider model identifier.
    :param cost_usd: Optional USD cost reported for the call.

    :return: Dictionary matching ``call_llm`` output shape.
    """
    return {
        "result": result,
        "model": model,
        "provider": "litellm",
        "finish_reason": "stop",
        "usage": {"input_tokens": 300, "output_tokens": 180},
        "cost_usd": cost_usd,
    }


def _make_reformulation_result() -> ReformulationResult:
    """
    Build a deterministic ``ReformulationResult`` fixture.

    :return: Populated ``ReformulationResult`` fixture.
    """
    return ReformulationResult(
        query=EstimationQuery(
            function="E-commerce loyalty checkout platform",
            capabilities=["OAuth2 authentication", "loyalty points engine"],
            sector="ecommerce",
        ),
        search_text="E-commerce loyalty checkout platform, ecommerce",
        sub_queries=["OAuth2 authentication", "loyalty points engine"],
        filters=SearchFilters(client_sectors=["ecommerce"]),
    )


def _make_chunk(chunk_id: int, *, content: str = "OAuth2 gateway baseline effort: 60 hours.") -> SearchResult:
    """
    Build a ``SearchResult`` fixture.

    :param chunk_id: Chunk identifier.
    :param content: Chunk text content.

    :return: Populated ``SearchResult`` fixture.
    """
    return SearchResult(
        chunk_id=chunk_id,
        document_id=1,
        chunk_type="budget_component",
        document_type="historical_budget",
        content=content,
        distance=0.19,
        source_path="budgets/bud-1.json",
        document_metadata={"budget_id": "BUD-1", "total_estimated_hours": 240, "country": "ES"},
    )


def _make_collaborators(
    *,
    reformulation: ReformulationResult | None = None,
    search_response: SearchResponse | None = None,
) -> tuple[MagicMock, MagicMock]:
    """
    Build mocked ``QueryReformulator`` and ``SemanticRetriever`` collaborators.

    :param reformulation: Optional custom ``ReformulationResult``.
    :param search_response: Optional custom ``SearchResponse``.

    :return: Tuple of mocked ``(reformulator, retriever)``.
    """
    reformulator = MagicMock(spec=QueryReformulator)
    reformulator.reformulate = AsyncMock(
        return_value=reformulation if reformulation is not None else _make_reformulation_result()
    )

    default_search = SearchResponse(
        query="OAuth2 authentication | loyalty points engine",
        k=5,
        mode="vector",
        search_time_ms=25,
        low_confidence=False,
        results=[_make_chunk(12), _make_chunk(19, content="Checkout cart module: 40 hours.")],
    )
    retriever = MagicMock(spec=SemanticRetriever)
    retriever.search_by_queries = AsyncMock(
        return_value=search_response if search_response is not None else default_search
    )
    return reformulator, retriever


def _source_ref(chunk_id: int, document_id: int = 1, evidence: str = "Baseline effort snippet") -> SourceReference:
    """
    Build a ``SourceReference`` fixture for estimator tests.

    :param chunk_id: Referenced chunk ID.
    :param document_id: Referenced document ID.
    :param evidence: Verbatim snippet.

    :return: Populated ``SourceReference``.
    """
    return SourceReference(chunk_id=chunk_id, document_id=document_id, evidence=evidence)


def _valid_estimate(*, sources: list[int] | None = None, top_source_ids: list[int] | None = None) -> Estimate:
    """
    Build a coherent ``Estimate`` fixture with customizable citation IDs.

    :param sources: Optional task-level citation IDs.
    :param top_source_ids: Optional top-level citation IDs.

    :return: Populated coherent ``Estimate`` fixture.
    """
    task_sources = [_source_ref(sid) for sid in ([12] if sources is None else sources)]
    citation_ids = [12, 19] if top_source_ids is None else top_source_ids
    return Estimate(
        total_estimated_hours=100,
        duration_weeks=3,
        modules=[
            WorkModule(
                name="Auth & Checkout",
                tasks=[
                    TaskItem(
                        name="OAuth2 gateway",
                        estimated_hours=60,
                        grounded=True,
                        sources=task_sources,
                    ),
                    TaskItem(
                        name="Checkout cart",
                        estimated_hours=40,
                        grounded=True,
                        sources=[_source_ref(19, evidence="Checkout cart module: 40 hours.")],
                    ),
                ],
            )
        ],
        sources=[
            SourceCitation(chunk_id=sid, relevance="high", used_for=f"Chunk {sid}")
            for sid in citation_ids
        ],
        assumptions=[
            Assumption(
                description="Loyalty points engine scope is ungrounded in retrieved chunks.",
                impact="high",
                rationale="No loyalty budget references matched retrieval.",
            )
        ],
        confidence="medium",
        reasoning="Grounded in retrieved chunks 12 and 19.",
        insufficient_context_explanation=None,
    )


@pytest.mark.anyio
async def test_estimate_from_transcript_happy_path_runs_all_five_stages() -> None:
    """
    GIVEN valid reformulation, retrieved chunks, and a valid grounded Estimate from call_llm
    WHEN RagEstimator.estimate_from_transcript is awaited
    THEN all 5 stages execute once, Estimate is returned, and rag_estimation_completed is logged with request_id and without PII.
    """
    reformulator, retriever = _make_collaborators()
    estimator = RagEstimator(
        reformulator,
        retriever,
        model="reasoner-fast",
        max_output_generation_tokens=8000,
        max_input_context_tokens=4000,
        use_u_pattern=True,
    )
    expected = _valid_estimate()
    client_transcript = "Client ACME (alice@acme.test) needs OAuth2 and loyalty checkout."

    with (
        patch(_CALL_LLM_TARGET, new_callable=AsyncMock, return_value=_make_llm_response(expected)) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await estimator.estimate_from_transcript(client_transcript, k=7, mode="hybrid")

    reformulator.reformulate.assert_awaited_once_with(client_transcript)
    retriever.search_by_queries.assert_awaited_once_with(
        ["OAuth2 authentication", "loyalty points engine"],
        k=7,
        mode="hybrid",
        filters=SearchFilters(client_sectors=["ecommerce"]),
        document_types=["historical_budget"],
    )
    assert reformulator.reformulate.return_value.filters == SearchFilters(client_sectors=["ecommerce"])
    mock_call_llm.assert_awaited_once()
    call_kwargs = mock_call_llm.call_args.kwargs
    assert call_kwargs["response_model"] is Estimate
    assert call_kwargs["opts"] == GenerationOptions(model="reasoner-fast", max_tokens=8000)
    assert '<source chunk_id="12"' in call_kwargs["user_prompt"]
    assert "<correction>" not in call_kwargs["user_prompt"]
    assert result == expected

    completed = [entry for entry in captured_logs if entry.get("event") == "rag_estimation_completed"]
    assert len(completed) == 1
    assert completed[0]["request_id"]
    assert completed[0]["confidence"] == "medium"
    assert completed[0]["kept_chunks"] == 2
    assert completed[0]["dropped_chunks"] == 0
    assert completed[0]["retried"] is False
    assert completed[0]["dangling_citations_count"] == 0
    verified = [entry for entry in captured_logs if entry.get("event") == "rag_citations_verified"]
    assert len(verified) == 1
    assert verified[0]["request_id"] == completed[0]["request_id"]
    assert verified[0]["grounded_lines"] == 2
    assert verified[0]["dangling_lines"] == 0
    assert verified[0]["dangling_citations"] == []
    assert "alice@acme.test" not in str(captured_logs)
    assert "ACME" not in str(captured_logs)

    stage_started = [entry["stage"] for entry in captured_logs if entry.get("event") == "rag_stage_started"]
    stage_completed = [entry["stage"] for entry in captured_logs if entry.get("event") == "rag_stage_completed"]
    expected_stages = ["reformulation", "retrieval", "context_assembly", "generation", "validation"]
    assert stage_started == expected_stages
    assert stage_completed == expected_stages


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("search_response", "max_input_context_tokens", "expected_reason"),
    [
        (
            SearchResponse(
                query="OAuth2",
                k=5,
                mode="vector",
                search_time_ms=10,
                low_confidence=True,
                results=[],
            ),
            4000,
            "low_confidence",
        ),
        (
            SearchResponse(
                query="OAuth2",
                k=5,
                mode="vector",
                search_time_ms=10,
                low_confidence=False,
                results=[_make_chunk(12, content=" ".join(["oversized"] * 60))],
            ),
            5,
            "empty_context",
        ),
    ],
    ids=["low_confidence_retrieval", "all_chunks_exceed_budget"],
)
async def test_estimate_from_transcript_short_circuits_without_calling_llm(
    search_response: SearchResponse,
    max_input_context_tokens: int,
    expected_reason: str,
) -> None:
    """
    GIVEN retrieval with low_confidence=True or chunks that all overflow max_input_context_tokens
    WHEN RagEstimator.estimate_from_transcript is awaited
    THEN an insufficient Estimate is returned immediately with zero call_llm calls and a short-circuit log.

    :param search_response: Mocked SearchResponse returned by search_by_queries.
    :param max_input_context_tokens: Input context token ceiling for the estimator.
    :param expected_reason: Expected reason logged in rag_estimation_short_circuited.
    """
    reformulator, retriever = _make_collaborators(search_response=search_response)
    estimator = RagEstimator(reformulator, retriever, max_input_context_tokens=max_input_context_tokens)

    with (
        patch(_CALL_LLM_TARGET, new_callable=AsyncMock) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await estimator.estimate_from_transcript("Need a custom checkout system.")

    mock_call_llm.assert_not_called()
    assert result.confidence == "insufficient"
    assert result.total_estimated_hours is None
    assert result.duration_weeks is None
    assert result.modules == []
    assert result.sources == []
    assert result.insufficient_context_explanation is not None

    events = [entry for entry in captured_logs if entry.get("event") == "rag_estimation_short_circuited"]
    assert len(events) == 1
    assert events[0]["request_id"]
    assert events[0]["reason"] == expected_reason


@pytest.mark.anyio
async def test_estimate_from_transcript_retries_once_and_repairs_invalid_estimate() -> None:
    """
    GIVEN an initial Estimate with a fabricated citation and hour mismatch, followed by a valid retry
    WHEN RagEstimator.estimate_from_transcript is awaited
    THEN call_llm runs twice with <correction> feedback and returns the repaired Estimate.
    """
    reformulator, retriever = _make_collaborators()
    estimator = RagEstimator(reformulator, retriever)
    bad_initial = _valid_estimate(sources=[999], top_source_ids=[12, 999]).model_copy(
        update={"total_estimated_hours": 50}
    )
    repaired = _valid_estimate()

    with (
        patch(
            _CALL_LLM_TARGET,
            new_callable=AsyncMock,
            side_effect=[
                _make_llm_response(bad_initial, cost_usd=0.0010),
                _make_llm_response(repaired, cost_usd=0.0015),
            ],
        ) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await estimator.estimate_from_transcript("Need OAuth2 and checkout.")

    assert mock_call_llm.await_count == 2
    retry_prompt = mock_call_llm.call_args_list[1].kwargs["user_prompt"]
    assert "<correction>" in retry_prompt
    assert "999" in retry_prompt
    assert "total_estimated_hours" in retry_prompt
    assert result == repaired

    completed = [entry for entry in captured_logs if entry.get("event") == "rag_estimation_completed"]
    assert completed[0]["retried"] is True
    assert completed[0]["dangling_citations_count"] == 0
    assert completed[0]["cost_usd"] == pytest.approx(0.0025)
    verified = [entry for entry in captured_logs if entry.get("event") == "rag_citations_verified"]
    assert verified[0]["retried"] is True
    assert verified[0]["dangling_citations"] == []


@pytest.mark.anyio
async def test_estimate_from_transcript_retries_incoherent_insufficient_estimate() -> None:
    """
    GIVEN an initial Estimate with confidence='insufficient' but non-null total_estimated_hours
    WHEN RagEstimator.estimate_from_transcript runs corrective retry
    THEN correction feedback instructs nulling totals and returns the repaired insufficient Estimate.
    """
    reformulator, retriever = _make_collaborators()
    estimator = RagEstimator(reformulator, retriever)
    bad_insufficient = Estimate(
        total_estimated_hours=40,
        duration_weeks=2,
        modules=[],
        sources=[],
        confidence="insufficient",
        reasoning="Contradictory output.",
        insufficient_context_explanation=None,
    )
    repaired_insufficient = Estimate(
        total_estimated_hours=None,
        duration_weeks=None,
        modules=[],
        sources=[],
        confidence="insufficient",
        reasoning="Missing evidence for loyalty scope.",
        insufficient_context_explanation="Historical chunks do not cover loyalty engine.",
    )

    with patch(
        _CALL_LLM_TARGET,
        new_callable=AsyncMock,
        side_effect=[
            _make_llm_response(bad_insufficient),
            _make_llm_response(repaired_insufficient),
        ],
    ) as mock_call_llm:
        result = await estimator.estimate_from_transcript("Need loyalty engine.")

    assert mock_call_llm.await_count == 2
    assert "total_estimated_hours=null" in mock_call_llm.call_args_list[1].kwargs["user_prompt"]
    assert result == repaired_insufficient


@pytest.mark.anyio
async def test_estimate_from_transcript_keeps_unrepaired_dangling_citations_visible_and_downgrades_to_low() -> None:
    """
    GIVEN both initial and retry Estimates remaining coherent but still citing fabricated chunk_id 999
    WHEN RagEstimator.estimate_from_transcript is awaited
    THEN dangling citations remain intact (not stripped), confidence becomes 'low', and warning telemetry is emitted.
    """
    reformulator, retriever = _make_collaborators()
    estimator = RagEstimator(reformulator, retriever)
    bad_citations = _valid_estimate(sources=[12, 999], top_source_ids=[12, 999])

    with (
        patch(
            _CALL_LLM_TARGET,
            new_callable=AsyncMock,
            side_effect=[
                _make_llm_response(bad_citations, cost_usd=None),
                _make_llm_response(bad_citations, cost_usd=None),
            ],
        ) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        result = await estimator.estimate_from_transcript("Need OAuth2 and checkout.")

    assert mock_call_llm.await_count == 2
    assert result.confidence == "low"
    assert [c.chunk_id for c in result.sources] == [12, 999]
    assert [ref.chunk_id for ref in result.modules[0].tasks[0].sources] == [12, 999]

    dangling_logs = [entry for entry in captured_logs if entry.get("event") == "rag_citations_dangling_detected"]
    assert len(dangling_logs) == 1
    assert dangling_logs[0]["dangling_citations"] == [999]
    assert dangling_logs[0]["dangling_lines"] == 1

    completed = [entry for entry in captured_logs if entry.get("event") == "rag_estimation_completed"]
    assert completed[0]["retried"] is True
    assert completed[0]["dangling_citations_count"] == 1
    assert completed[0]["cost_usd"] is None
    assert dangling_logs[0]["request_id"] == completed[0]["request_id"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("side_effect", "expected_error_type", "match_pattern"),
    [
        (
            [LLMProviderError("Provider timeout")],
            "LLMProviderError",
            r"Grounded estimation failed",
        ),
        (
            [
                _make_llm_response(_valid_estimate().model_copy(update={"total_estimated_hours": 10})),
                _make_llm_response(_valid_estimate().model_copy(update={"total_estimated_hours": 10})),
            ],
            "coherence_violation",
            r"coherence rules",
        ),
        (
            [
                _make_llm_response(
                    Estimate(
                        total_estimated_hours=40,
                        duration_weeks=2,
                        modules=[
                            WorkModule(
                                name="Auth",
                                tasks=[TaskItem(name="OAuth2", estimated_hours=None, grounded=False, sources=[])],
                            )
                        ],
                        sources=[],
                        confidence="low",
                        reasoning="Only ungrounded tasks.",
                        insufficient_context_explanation=None,
                    )
                ),
                _make_llm_response(
                    Estimate(
                        total_estimated_hours=40,
                        duration_weeks=2,
                        modules=[
                            WorkModule(
                                name="Auth",
                                tasks=[TaskItem(name="OAuth2", estimated_hours=None, grounded=False, sources=[])],
                            )
                        ],
                        sources=[],
                        confidence="low",
                        reasoning="Only ungrounded tasks.",
                        insufficient_context_explanation=None,
                    )
                ),
            ],
            "coherence_violation",
            r"coherence rules",
        ),
    ],
    ids=["llm_provider_error", "unrepaired_coherence_violation", "all_ungrounded_non_insufficient"],
)
async def test_estimate_from_transcript_raises_rag_generation_error_on_failure(
    side_effect: list[Any],
    expected_error_type: str,
    match_pattern: str,
) -> None:
    """
    GIVEN an LLMProviderError or an unrepaired coherence violation after corrective retry
    WHEN RagEstimator.estimate_from_transcript is awaited
    THEN rag_estimation_failed is logged without PII and RagGenerationError is raised.

    :param side_effect: Mocked call_llm side effects.
    :param expected_error_type: Expected error_type field in rag_estimation_failed log.
    :param match_pattern: Regex matching expected RagGenerationError message.
    """
    reformulator, retriever = _make_collaborators()
    estimator = RagEstimator(reformulator, retriever)

    with (
        patch(_CALL_LLM_TARGET, new_callable=AsyncMock, side_effect=side_effect),
        structlog.testing.capture_logs() as captured_logs,
    ):
        with pytest.raises(RagGenerationError, match=match_pattern):
            await estimator.estimate_from_transcript("Confidential client alice@example.com needs OAuth2.")

    failed = [entry for entry in captured_logs if entry.get("event") == "rag_estimation_failed"]
    assert len(failed) == 1
    assert failed[0]["request_id"]
    assert failed[0]["error_type"] == expected_error_type
    assert "alice@example.com" not in str(captured_logs)


@pytest.mark.anyio
async def test_estimate_from_transcript_idempotency_hit_and_conflict() -> None:
    """
    GIVEN a RagEstimator configured with an IdempotencyStore
    WHEN estimate_from_transcript is called twice with the same key and transcript, and then with a different transcript
    THEN the second call hits cache without calling reformulator/retriever/LLM and the third raises IdempotencyConflictError.
    """
    reformulator, retriever = _make_collaborators()
    store = IdempotencyStore(redis_client=None, ttl_seconds=60)
    estimator = RagEstimator(reformulator, retriever, idempotency_store=store)
    expected = _valid_estimate()

    with (
        patch(_CALL_LLM_TARGET, new_callable=AsyncMock, return_value=_make_llm_response(expected)) as mock_call_llm,
        structlog.testing.capture_logs() as captured_logs,
    ):
        first = await estimator.estimate_from_transcript(
            "Need OAuth2 loyalty portal.",
            idempotency_key="idem-happy-1",
        )
        second = await estimator.estimate_from_transcript(
            "Need OAuth2 loyalty portal.",
            idempotency_key="idem-happy-1",
        )

    assert first == expected
    assert second == expected
    reformulator.reformulate.assert_awaited_once()
    retriever.search_by_queries.assert_awaited_once()
    mock_call_llm.assert_awaited_once()
    assert any(entry.get("event") == "rag_idempotency_hit" for entry in captured_logs)

    with pytest.raises(IdempotencyConflictError, match=r"different transcript"):
        await estimator.estimate_from_transcript(
            "Completely different project scope.",
            idempotency_key="idem-happy-1",
        )


@pytest.mark.anyio
async def test_estimate_from_transcript_caches_short_circuited_insufficient_estimate() -> None:
    """
    GIVEN a RagEstimator with IdempotencyStore when retrieval returns low_confidence=True
    WHEN estimate_from_transcript is called twice with the same idempotency_key and transcript
    THEN the short-circuited insufficient Estimate is cached and returned on retry without re-querying.
    """
    low_confidence_search = SearchResponse(
        query="OAuth2",
        k=5,
        mode="vector",
        search_time_ms=10,
        low_confidence=True,
        results=[],
    )
    reformulator, retriever = _make_collaborators(search_response=low_confidence_search)
    store = IdempotencyStore(redis_client=None, ttl_seconds=60)
    estimator = RagEstimator(reformulator, retriever, idempotency_store=store)

    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock) as mock_call_llm:
        first = await estimator.estimate_from_transcript(
            "Custom quantum project.",
            idempotency_key="idem-short-1",
        )
        second = await estimator.estimate_from_transcript(
            "Custom quantum project.",
            idempotency_key="idem-short-1",
        )

    assert first.confidence == "insufficient"
    assert second == first
    reformulator.reformulate.assert_awaited_once()
    retriever.search_by_queries.assert_awaited_once()
    mock_call_llm.assert_not_called()


@pytest.mark.anyio
async def test_estimate_from_transcript_pins_historical_budget_when_reformulation_has_no_filters() -> None:
    """
    GIVEN a ReformulationResult with filters=None
    WHEN RagEstimator.estimate_from_transcript is awaited
    THEN retrieval still receives SearchFilters(document_types=['historical_budget']).
    """
    no_filter_reformulation = _make_reformulation_result().model_copy(update={"filters": None})
    reformulator, retriever = _make_collaborators(reformulation=no_filter_reformulation)
    estimator = RagEstimator(reformulator, retriever)
    expected = _valid_estimate()

    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock, return_value=_make_llm_response(expected)):
        await estimator.estimate_from_transcript("Need OAuth2 and checkout.")

    retriever.search_by_queries.assert_awaited_once_with(
        ["OAuth2 authentication", "loyalty points engine"],
        k=5,
        mode="vector",
        filters=None,
        document_types=["historical_budget"],
    )


@pytest.mark.anyio
async def test_estimate_from_transcript_with_details_returns_kept_chunks_and_citation_report() -> None:
    """
    GIVEN a full non-short-circuited estimation run
    WHEN RagEstimator.estimate_from_transcript_with_details is awaited
    THEN RagEstimationResult returns the validated Estimate, ordered kept_chunks, and CitationReport.
    """
    reformulator, retriever = _make_collaborators()
    estimator = RagEstimator(reformulator, retriever)
    expected = _valid_estimate()

    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock, return_value=_make_llm_response(expected)):
        result = await estimator.estimate_from_transcript_with_details("Need OAuth2 and checkout.")

    assert isinstance(result, RagEstimationResult)
    assert result.estimate == expected
    assert [chunk.chunk_id for chunk in result.kept_chunks] == [12, 19]
    assert isinstance(result.citation_report, CitationReport)
    assert result.citation_report.total_lines == 2
    assert result.citation_report.grounded_lines == 2
    assert result.citation_report.verified_citations == [12, 19]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("search_response", "max_input_context_tokens"),
    [
        (
            SearchResponse(
                query="OAuth2",
                k=5,
                mode="vector",
                search_time_ms=10,
                low_confidence=True,
                results=[],
            ),
            4000,
        ),
        (
            SearchResponse(
                query="OAuth2",
                k=5,
                mode="vector",
                search_time_ms=10,
                low_confidence=False,
                results=[_make_chunk(12, content=" ".join(["oversized"] * 60))],
            ),
            5,
        ),
    ],
    ids=["low_confidence_short_circuit", "empty_context_short_circuit"],
)
async def test_estimate_from_transcript_with_details_short_circuits_with_empty_chunks_and_null_report(
    search_response: SearchResponse,
    max_input_context_tokens: int,
) -> None:
    """
    GIVEN retrieval returning low_confidence=True or chunks overflowing the context token budget
    WHEN RagEstimator.estimate_from_transcript_with_details is awaited
    THEN RagEstimationResult contains an insufficient Estimate, kept_chunks=[], and citation_report=None.

    :param search_response: Mocked SearchResponse triggering short-circuiting.
    :param max_input_context_tokens: Input context token limit.
    """
    reformulator, retriever = _make_collaborators(search_response=search_response)
    estimator = RagEstimator(reformulator, retriever, max_input_context_tokens=max_input_context_tokens)

    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock) as mock_call_llm:
        result = await estimator.estimate_from_transcript_with_details("Need custom architecture.")

    mock_call_llm.assert_not_called()
    assert result.estimate.confidence == "insufficient"
    assert result.kept_chunks == []
    assert result.citation_report is None


@pytest.mark.anyio
async def test_estimate_from_transcript_with_details_idempotency_hit_returns_empty_chunks_and_null_report() -> None:
    """
    GIVEN a cached estimate stored under an idempotency_key
    WHEN RagEstimator.estimate_from_transcript_with_details is awaited on replay
    THEN it returns the cached Estimate with kept_chunks=[] and citation_report=None.
    """
    reformulator, retriever = _make_collaborators()
    store = IdempotencyStore(redis_client=None, ttl_seconds=60)
    estimator = RagEstimator(reformulator, retriever, idempotency_store=store)
    expected = _valid_estimate()

    with patch(_CALL_LLM_TARGET, new_callable=AsyncMock, return_value=_make_llm_response(expected)):
        first = await estimator.estimate_from_transcript_with_details(
            "Need OAuth2 loyalty portal.",
            idempotency_key="idem-details-1",
        )
        replay = await estimator.estimate_from_transcript_with_details(
            "Need OAuth2 loyalty portal.",
            idempotency_key="idem-details-1",
        )

    assert first.citation_report is not None
    assert len(first.kept_chunks) == 2
    assert replay.estimate == expected
    assert replay.kept_chunks == []
    assert replay.citation_report is None
