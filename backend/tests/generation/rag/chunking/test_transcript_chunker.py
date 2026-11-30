# tests/generation/rag/test_transcript_chunker.py
"""
Offline unit tests for strict transcript schemas and ``TopicSegmentationChunker``.
"""

# --- Python Standard Library ---
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

# --- Third Party Libraries ---
from pydantic import ValidationError
import pytest

# --- App modules ---
from aie_estimator.domain.schemas.embeddings import TranscriptDocument, TranscriptMetadata
from aie_estimator.generation.rag.chunking.transcript import TopicSegmentationChunker, _parse_utterances


def _make_embedder(vectors: list[list[float]]) -> MagicMock:
    """Build a mocked ``OpenAIEmbedder`` returning deterministic unit vectors."""
    embedder = MagicMock()
    embedder.embed_many = AsyncMock(return_value=vectors)
    return embedder


@pytest.mark.parametrize(
    ("payload", "pattern"),
    [
        (
            {
                "meeting_id": "MTG-1",
                "raw_text": "[09:00:00] Speaker_1: Hello",
                "metadata": {"meeting_date": "2025-01-15", "extra_key": "nope"},
            },
            r"Extra inputs are not permitted",
        ),
        (
            {
                "meeting_id": "   ",
                "raw_text": "[09:00:00] Speaker_1: Hello",
                "metadata": {"meeting_date": "2025-01-15"},
            },
            r"at least 1 character",
        ),
        (
            {
                "meeting_id": "MTG-1",
                "raw_text": "   ",
                "metadata": {"meeting_date": "2025-01-15"},
            },
            r"at least 1 character",
        ),
        (
            {
                "meeting_id": "MTG-1",
                "raw_text": "[09:00:00] Speaker_1: Hello",
                "metadata": {"meeting_date": "2025-01-15"},
                "unknown": 1,
            },
            r"Extra inputs are not permitted",
        ),
    ],
)
def test_transcript_schema_rejects_invalid_inputs(payload: dict[str, object], pattern: str) -> None:
    """
    GIVEN an invalid ``TranscriptDocument`` payload with extra keys or blank fields
    WHEN ``TranscriptDocument.model_validate`` is called
    THEN Pydantic raises ``ValidationError``.
    """
    with pytest.raises(ValidationError, match=pattern):
        TranscriptDocument.model_validate(payload)


def test_parse_utterances_tagged_with_continuations() -> None:
    """
    GIVEN a transcript with ``[HH:MM:SS] Speaker: text`` lines and a continuation line
    WHEN ``_parse_utterances`` parses the text
    THEN continuation lines are appended to the preceding utterance.
    """
    raw = (
        "Meeting notes header\n"
        "[10:00:00] Speaker_1: First turn.\n"
        "Continued sentence.\n"
        "[10:00:30] Speaker_2: Second turn."
    )
    utterances = _parse_utterances(raw)

    assert len(utterances) == 3
    assert utterances[0].speaker is None
    assert utterances[0].text == "Meeting notes header"
    assert utterances[1].speaker == "Speaker_1"
    assert utterances[1].timestamp == "10:00:00"
    assert utterances[1].text == "First turn. Continued sentence."
    assert utterances[2].speaker == "Speaker_2"


def test_parse_utterances_untagged_legacy_fallback() -> None:
    """
    GIVEN an untagged legacy transcript separated by blank lines
    WHEN ``_parse_utterances`` parses the text
    THEN it emits one ``Utterance`` per paragraph block with ``speaker=None``.
    """
    raw = "Paragraph one.\n\nParagraph two."
    utterances = _parse_utterances(raw)

    assert len(utterances) == 2
    assert all(u.speaker is None and u.timestamp is None for u in utterances)
    assert [u.text for u in utterances] == ["Paragraph one.", "Paragraph two."]


@pytest.mark.anyio
async def test_short_transcript_bypasses_embedder() -> None:
    """
    GIVEN a transcript with fewer than 3 utterances
    WHEN ``TopicSegmentationChunker.chunk`` runs
    THEN it emits a single ``{meeting_id}::topic-0`` chunk without calling the embedder.
    """
    embedder = _make_embedder([])
    chunker = TopicSegmentationChunker(embedder=embedder)
    doc = TranscriptDocument(
        meeting_id="MTG-SHORT",
        raw_text="[09:00:00] Speaker_1: Quick check-in.\n[09:00:20] Speaker_2: All good.",
        metadata=TranscriptMetadata(meeting_date="2025-01-15", sector="finance", phase="delivery"),
    )

    result = await chunker.chunk([doc])

    embedder.embed_many.assert_not_called()
    assert result.extra_api_calls == 0
    assert result.extra_cost_usd == 0.0
    assert len(result.chunks) == 1
    chunk = result.chunks[0]
    assert chunk.chunk_id == "MTG-SHORT::topic-0"
    assert "[Meeting: MTG-SHORT | Date: 2025-01-15 | Phase: delivery | Sector: finance]" in chunk.text
    assert "[Speakers:" not in chunk.text
    assert chunk.metadata["chunk_type"] == "transcript_topic"
    assert chunk.metadata["dominant_speaker"] == "Speaker_1"
    assert chunk.metadata["start_timestamp"] == "09:00:00"
    assert chunk.metadata["end_timestamp"] == "09:00:20"


@pytest.mark.anyio
async def test_topic_segmentation_splits_on_similarity_and_respects_min_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN 4 utterances where utterance 1->2 has high similarity, 2->3 has orthogonal vectors
    WHEN ``TopicSegmentationChunker.chunk`` runs with ``min_chunk_tokens=10``
    THEN it groups utterances into 2 topic blocks and emits flat JSONB metadata and telemetry.
    """
    logged: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(
        "aie_estimator.generation.rag.chunking.helpers.log.info",
        lambda event, **kw: logged.append((event, kw)),
    )

    # Utterance 0->1: same direction (sim=1.0); 1->2: orthogonal (sim=0.0 < 0.55); 2->3: same (sim=1.0).
    vectors = [
        [1.0, 0.0],
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 1.0],
    ]
    embedder = _make_embedder(vectors)
    chunker = TopicSegmentationChunker(
        embedder=embedder,
        similarity_threshold=0.55,
        min_chunk_tokens=10,
        max_chunk_tokens=800,
    )
    doc = TranscriptDocument(
        meeting_id="MTG-MULTI",
        raw_text=(
            "[10:00:00] Speaker_1: We need OAuth 2.0 and SAML authentication for enterprise users.\n"
            "[10:00:30] Speaker_2: Confirmed, OAuth 2.0 with PKCE and 15 minute JWT tokens.\n"
            "[10:01:00] Speaker_2: Now let us switch to PostgreSQL pgvector indexing and JSONB filters.\n"
            "[10:01:30] Speaker_1: We will use HNSW cosine distance with flat JSONB metadata."
        ),
        metadata=TranscriptMetadata(meeting_date="2025-02-03"),
    )

    result = await chunker.chunk([doc])

    embedder.embed_many.assert_awaited_once()
    assert result.extra_api_calls == 1
    assert result.extra_cost_usd >= 0.0
    assert len(result.chunks) == 2
    assert [c.chunk_id for c in result.chunks] == ["MTG-MULTI::topic-0", "MTG-MULTI::topic-1"]
    assert result.chunks[0].metadata == {
        "meeting_id": "MTG-MULTI",
        "block_index": 0,
        "speakers": "Speaker_1, Speaker_2",
        "dominant_speaker": "Speaker_1",
        "start_timestamp": "10:00:00",
        "end_timestamp": "10:00:30",
        "utterance_count": 2,
        "chunk_type": "transcript_topic",
    }
    assert result.chunks[1].metadata["block_index"] == 1
    assert result.chunks[1].metadata["utterance_count"] == 2
    assert logged[0][0] == "transcript_chunking_completed"
    assert logged[0][1]["transcripts"] == 1
    assert logged[0][1]["chunks"] == 2


@pytest.mark.anyio
async def test_max_chunk_tokens_forces_split_at_utterance_boundary() -> None:
    """
    GIVEN 3 identical-topic utterances exceeding ``max_chunk_tokens``
    WHEN ``TopicSegmentationChunker.chunk`` runs
    THEN it forces splits at utterance boundaries even when cosine similarity is 1.0.
    """
    embedder = _make_embedder([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    chunker = TopicSegmentationChunker(
        embedder=embedder,
        similarity_threshold=0.55,
        min_chunk_tokens=1,
        max_chunk_tokens=15,
    )
    doc = TranscriptDocument(
        meeting_id="MTG-MAX",
        raw_text=(
            "[09:00:00] Speaker_1: Detailed requirement discussion about authentication tokens and scopes.\n"
            "[09:00:30] Speaker_2: Detailed requirement discussion about database storage and backups.\n"
            "[09:01:00] Speaker_1: Detailed requirement discussion about audit logging and retention."
        ),
        metadata=TranscriptMetadata(meeting_date="2025-03-01"),
    )

    result = await chunker.chunk([doc])

    assert len(result.chunks) == 3
    assert [c.chunk_id for c in result.chunks] == [
        "MTG-MAX::topic-0",
        "MTG-MAX::topic-1",
        "MTG-MAX::topic-2",
    ]


@pytest.fixture
def sample_transcript_text() -> str:
    """Load the synthetic multi-topic sample transcript outside async test bodies."""
    sample_path = Path(__file__).resolve().parents[3] / "data" / "samples" / "transcript_sample.txt"
    return sample_path.read_text(encoding="utf-8")


@pytest.mark.anyio
async def test_sample_transcript_parses_and_chunks(sample_transcript_text: str) -> None:
    """
    GIVEN the synthetic ``backend/data/samples/transcript_sample.txt`` fixture
    WHEN parsed and segmented with a mocked embedder
    THEN it produces valid topic chunks with flat JSONB metadata.
    """
    utterances = _parse_utterances(sample_transcript_text)
    assert len(utterances) == 16

    vectors = [[1.0, 0.0] if i < 5 else [0.0, 1.0] for i in range(len(utterances))]
    chunker = TopicSegmentationChunker(
        embedder=_make_embedder(vectors),
        min_chunk_tokens=10,
        max_chunk_tokens=800,
    )
    doc = TranscriptDocument(
        meeting_id="MTG-SAMPLE-01",
        raw_text=sample_transcript_text,
        metadata=TranscriptMetadata(meeting_date="2025-04-01", sector="finance", phase="discovery"),
    )

    result = await chunker.chunk([doc])
    assert len(result.chunks) == 2
    assert all(c.metadata["chunk_type"] == "transcript_topic" for c in result.chunks)
