# tests/generation/rag/analysis/test_comparison.py
"""
Offline unit tests for ``ChunkingComparator``, ``evaluate_transcript_segmentation``,
and the shared ``percentile`` helper.

Uses deterministic fake ``Chunker`` implementations and mocked ``OpenAIEmbedder``
calls to verify memoization, token distribution math, ``Chunker | None`` skipping,
top-k cosine ranking, and structured log events with zero network calls.
"""

# --- Python Standard Library ---
from pathlib import Path
from unittest.mock import AsyncMock

# --- Third Party Libraries ---
import pytest
import structlog

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import (
    BudgetComponent,
    Chunk,
    ChunkingResult,
    ClientMetadata,
    HistoricalBudget,
    TranscriptDocument,
    TranscriptMetadata,
)
from aie_estimator.generation.rag.analysis.comparison import (
    ChunkingComparator,
    evaluate_transcript_segmentation,
)
from aie_estimator.generation.rag.analysis.similarity import percentile
from scripts import compare_chunkers


class _FakeChunker:
    """Deterministic in-memory chunker double tracking invocation count."""

    def __init__(self, strategy_name: str, chunks: list[Chunk], *, extra_cost_usd: float = 0.0) -> None:
        self._strategy_name = strategy_name
        self._chunks = chunks
        self._extra_cost_usd = extra_cost_usd
        self.call_count = 0

    @property
    def strategy_name(self) -> str:
        return self._strategy_name

    async def chunk(self, budgets: list[HistoricalBudget]) -> ChunkingResult:
        self.call_count += 1
        return ChunkingResult(
            chunks=self._chunks,
            extra_api_calls=1 if self._extra_cost_usd > 0 else 0,
            extra_cost_usd=self._extra_cost_usd,
            latency_ms=12.5,
        )


def _sample_budgets() -> list[HistoricalBudget]:
    """Build a minimal valid HistoricalBudget list for offline tests."""
    return [
        HistoricalBudget(
            budget_id="BUD-TEST-001",
            client_metadata=ClientMetadata(name="SecretClient", sector="finance", country="ES"),
            project_summary="OAuth mobile banking API",
            main_technology="python_fastapi",
            year=2025,
            total_estimated_hours=120,
            components=[
                BudgetComponent(
                    component_id="AUTH-001",
                    name="OAuth backend",
                    description="OAuth 2.0 and JWT session management.",
                    tech_stack=["fastapi", "postgresql"],
                    estimated_hours=120,
                    complexity="high",
                )
            ],
        )
    ]


@pytest.mark.parametrize(
    ("values", "rank", "expected"),
    [
        ([], 50.0, 0.0),
        ([42], 95.0, 42.0),
        ([10, 20, 30, 40, 50], 50.0, 30.0),
        ([10, 20, 30, 40, 50], 95.0, 40.0),
    ],
)
def test_percentile_handles_empty_and_ranked_sequences(
    values: list[int],
    rank: float,
    expected: float,
) -> None:
    """
    GIVEN numeric sequences of varying lengths
    WHEN percentile is called with a valid rank
    THEN it returns 0.0 for empty input and the nearest-rank value otherwise.
    """
    assert percentile(values, rank) == pytest.approx(expected)


def test_percentile_rejects_out_of_range_rank() -> None:
    """
    GIVEN a percentile rank outside [0.0, 100.0]
    WHEN percentile is called
    THEN it raises ValueError.
    """
    with pytest.raises(ValueError, match=r"percentile_rank"):
        percentile([1, 2, 3], 120.0)


@pytest.mark.anyio
async def test_comparator_memoizes_and_skips_none_strategies() -> None:
    """
    GIVEN a registry with one active chunker, one empty chunker, and one None entry
    WHEN compare() and compute_stats() are called on the same budgets object
    THEN each active chunker runs once, None is recorded in skipped_strategies, and logs match taxonomy.
    """
    budgets = _sample_budgets()
    chunks = [
        Chunk(chunk_id="BUD-TEST-001::c1", text="OAuth 2.0 fintech backend", metadata={}, token_count=10),
        Chunk(chunk_id="BUD-TEST-001::c2", text="PostgreSQL ledger migration", metadata={}, token_count=900),
    ]
    active_chunker = _FakeChunker("structural", chunks, extra_cost_usd=0.002)
    empty_chunker = _FakeChunker("empty", [])

    fake_embedder = AsyncMock()
    # First embed_many call embeds the 1 query; second embeds the 2 chunks of "structural".
    fake_embedder.embed_many = AsyncMock(
        side_effect=[
            [[1.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
        ]
    )

    comparator = ChunkingComparator(
        chunkers={
            "structural": active_chunker,
            "empty": empty_chunker,
            "contextual_retrieval": None,
        },
        embedder=fake_embedder,
        embedding_model="text-embedding-3-small",
    )

    with structlog.testing.capture_logs() as captured:
        stats, skipped = await comparator.compute_stats(budgets)
        queries = await comparator.run_queries(budgets, queries=["OAuth fintech"], top_k=1)
        # Second call with the same budgets object must reuse memoized chunks.
        stats_again, skipped_again = await comparator.compute_stats(budgets)

    assert active_chunker.call_count == 1
    assert empty_chunker.call_count == 1
    assert skipped == {"contextual_retrieval": "missing_credentials"}
    assert skipped_again == {"contextual_retrieval": "missing_credentials"}
    assert stats["structural"].n_chunks == 2
    assert stats_again["structural"].n_chunks == 2
    assert stats_again["structural"].n_orphan_chunks == 1
    assert stats_again["structural"].n_obese_chunks == 1
    assert stats_again["structural"].extra_cost_usd == pytest.approx(0.002)
    assert stats_again["structural"].total_cost_usd >= 0.002
    assert stats_again["empty"].n_chunks == 0
    assert stats_again["empty"].token_distribution.min == 0

    top = queries["structural"][0].top_k
    assert len(top) == 1
    assert top[0].chunk_id == "BUD-TEST-001::c1"
    assert top[0].cosine == pytest.approx(1.0)

    events = [entry["event"] for entry in captured]
    assert "chunking_comparison_started" in events
    assert "chunking_comparison_strategy_skipped" in events
    assert "chunking_comparison_completed" in events


@pytest.mark.anyio
async def test_comparator_requires_embedder_for_queries() -> None:
    """
    GIVEN a ChunkingComparator initialized with embedder=None
    WHEN run_queries is called with a non-empty query list
    THEN it raises ValueError.
    """
    budgets = _sample_budgets()
    comparator = ChunkingComparator(chunkers={"structural": _FakeChunker("structural", [])}, embedder=None)
    with pytest.raises(ValueError, match=r"OpenAIEmbedder is required"):
        await comparator.run_queries(budgets, queries=["OAuth"], top_k=1)


@pytest.mark.anyio
async def test_evaluate_transcript_segmentation_sweeps_thresholds() -> None:
    """
    GIVEN a short multi-turn TranscriptDocument and mocked embedder
    WHEN evaluate_transcript_segmentation runs across two thresholds
    THEN it returns one TranscriptThresholdResult per threshold without network calls.
    """
    doc = TranscriptDocument(
        meeting_id="MTG-TEST-01",
        raw_text=(
            "[09:00:05] Consultant: Let us review OAuth and JWT requirements.\n"
            "[09:00:30] Client_CTO: Yes, PKCE and refresh rotation are required.\n"
            "[09:01:10] Client_Lead: Switching to PostgreSQL 17 and pgvector HNSW.\n"
        ),
        metadata=TranscriptMetadata(meeting_date="2025-04-01", sector="finance", phase="discovery"),
    )
    fake_embedder = AsyncMock()
    # Orthogonal third utterance produces cosine 0.0 < 0.55 and >= 0.0, exercising threshold sensitivity.
    fake_embedder.embed_many = AsyncMock(
        return_value=[
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    )

    results = await evaluate_transcript_segmentation([doc], fake_embedder, thresholds=(0.45, 0.55))

    assert [item.threshold for item in results] == [0.45, 0.55]
    assert all(item.n_chunks >= 1 for item in results)


def test_compare_chunkers_cli_json_and_output_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a mocked chunker registry with one active strategy and one None strategy
    WHEN compare_chunkers.main() runs with --json, --queries, --resolve-parents, and --output
    THEN it prints stats, skips the None strategy, resolves parent previews, and writes Markdown.
    """
    chunks = [
        Chunk(chunk_id="BUD-TEST-001::parent", text="Full budget parent text", metadata={}, token_count=40),
        Chunk(chunk_id="BUD-TEST-001::AUTH-001", text="OAuth 2.0 backend", metadata={}, token_count=15),
    ]
    fake_registry = {
        "hierarchical": _FakeChunker("hierarchical", chunks),
        "contextual_retrieval": None,
    }
    fake_embedder = AsyncMock()
    fake_embedder.embed_many = AsyncMock(
        side_effect=[
            [[1.0, 0.0]],
            [[0.1, 0.9], [1.0, 0.0]],
        ]
    )

    monkeypatch.setattr(compare_chunkers, "get_openai_client", lambda: object())
    monkeypatch.setattr(compare_chunkers, "get_embedder", lambda _client: fake_embedder)
    monkeypatch.setattr(compare_chunkers, "get_anthropic_client", lambda: None)
    monkeypatch.setattr(compare_chunkers, "get_chunker_registry", lambda **_kwargs: fake_registry)
    monkeypatch.setattr(compare_chunkers, "_load_budgets", lambda _path: _sample_budgets())

    report_path = tmp_path / "CHUNKING_COMPARISON.md"
    exit_code = compare_chunkers.main(
        [
            "--json",
            "--strategies",
            "all",
            "--queries",
            "OAuth backend",
            "--show-stats",
            "--show-top-k",
            "1",
            "--resolve-parents",
            "--output",
            str(report_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "hierarchical" in captured.out
    assert "[skipped] contextual_retrieval: missing_credentials" in captured.out
    assert "parent BUD-TEST-001::parent" in captured.out
    report = report_path.read_text(encoding="utf-8")
    assert "## Budget Corpus Health" in report
    assert "### Skipped Strategies" in report
    assert "## Top-k Retrieval Signals" in report


def test_compare_chunkers_cli_plain_text_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """
    GIVEN a plain-text transcript file and mocked embedder
    WHEN compare_chunkers.main() runs with --plain-text and --output
    THEN it evaluates transcript thresholds and writes the Transcript Topic Segmentation section.
    """
    transcript_file = tmp_path / "sample.txt"
    transcript_file.write_text(
        "[09:00:05] Consultant: OAuth requirements.\n"
        "[09:00:30] Client_CTO: PKCE and JWT.\n"
        "[09:01:10] Client_Lead: PostgreSQL pgvector.\n",
        encoding="utf-8",
    )
    fake_embedder = AsyncMock()
    fake_embedder.embed_many = AsyncMock(return_value=[[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

    monkeypatch.setattr(compare_chunkers, "get_openai_client", lambda: object())
    monkeypatch.setattr(compare_chunkers, "get_embedder", lambda _client: fake_embedder)
    monkeypatch.setattr(compare_chunkers, "get_anthropic_client", lambda: None)
    monkeypatch.setattr(compare_chunkers, "get_chunker_registry", lambda **_kwargs: {})

    report_path = tmp_path / "transcript_report.md"
    exit_code = compare_chunkers.main(
        [
            "--plain-text",
            str(transcript_file),
            "--transcript-thresholds",
            "0.55",
            "--output",
            str(report_path),
        ]
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "Transcript Topic Segmentation:" in captured.out
    assert "## Transcript Topic Segmentation" in report_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("argv", "expected_err"),
    [
        (["--json", "--strategies", "contextual_retrieval"], "unavailable"),
        (["--json", "--strategies", "nonexistent"], "Unknown strategy"),
        (["--plain-text"], "OPENAI_API_KEY"),
    ],
)
def test_compare_chunkers_cli_error_exits(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    expected_err: str,
) -> None:
    """
    GIVEN missing strategy credentials, unknown strategy name, or missing embedder for --plain-text
    WHEN compare_chunkers.main() is invoked
    THEN it prints a diagnostic error to stderr and exits with code 1.
    """
    monkeypatch.setattr(compare_chunkers, "get_openai_client", lambda: None)
    monkeypatch.setattr(compare_chunkers, "get_embedder", lambda _client: None)
    monkeypatch.setattr(compare_chunkers, "get_anthropic_client", lambda: None)
    monkeypatch.setattr(
        compare_chunkers,
        "get_chunker_registry",
        lambda **_kwargs: {"structural": _FakeChunker("structural", []), "contextual_retrieval": None},
    )

    exit_code = compare_chunkers.main(argv)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert expected_err in captured.err
