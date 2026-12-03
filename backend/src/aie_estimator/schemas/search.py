# src/aie_estimator/schemas/search.py
"""
Strict Pydantic v2 data contracts for the RAG semantic search endpoint.

Models ``SearchRequest``, ``SearchResult``, and ``SearchResponse`` with
``extra="forbid"`` and whitespace stripping so invalid queries or out-of-range
``k`` bounds fail with HTTP 422 before hitting the embedder or database.
"""

# --- Python Standard Library ---
from typing import Any, Final

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_SEARCH_K: Final[int] = 5
MAX_SEARCH_K: Final[int] = 50


class SearchRequest(BaseModel):
    """Request payload for semantic k-nearest-neighbor chunk retrieval."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # str_strip_whitespace=True runs before min_length=1, so whitespace-only queries fail with HTTP 422.
    query: str = Field(min_length=1, description="Natural-language search query.")
    k: int = Field(
        default=DEFAULT_SEARCH_K,
        ge=1,
        le=MAX_SEARCH_K,
        description="Maximum number of nearest chunks to return (1-50).",
    )


class SearchResult(BaseModel):
    """Single ranked chunk match returned by ``POST /api/v1/search``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chunk_id: int = Field(ge=1, description="Primary key of the matched public.chunks row.")
    document_id: int = Field(ge=1, description="Foreign key of the parent public.documents row.")
    chunk_type: str = Field(min_length=1, description="Chunk category persisted in public.chunks.chunk_type.")
    content: str = Field(min_length=1, description="Persisted chunk text content.")
    # Unbounded float: floating-point rounding on identical vectors can produce tiny negative values (e.g. -1e-16).
    distance: float = Field(description="Cosine distance (<=>) between query embedding and chunk embedding.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Persisted JSONB chunk metadata.")


class SearchResponse(BaseModel):
    """Response envelope returned by ``POST /api/v1/search``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, description="Normalized query string executed by the retriever.")
    k: int = Field(ge=1, le=MAX_SEARCH_K, description="Requested maximum result count.")
    search_time_ms: int = Field(ge=0, description="End-to-end search latency in milliseconds.")
    results: list[SearchResult] = Field(default_factory=list, description="Chunks ordered by ascending distance.")
