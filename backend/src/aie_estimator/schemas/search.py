# src/aie_estimator/schemas/search.py
"""
Strict Pydantic v2 data contracts for the RAG semantic search endpoint.

Models ``SearchRequest``, ``SearchResult``, and ``SearchResponse`` with
``extra="forbid"`` and whitespace stripping so invalid queries or out-of-range
``k`` bounds fail with HTTP 422 before hitting the embedder or database.
"""

# --- Python Standard Library ---
from typing import Any, Final, Literal, Self

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

# --- App modules ---
from aie_estimator.schemas.embeddings import Complexity, DocumentType, Sector

DEFAULT_SEARCH_K: Final[int] = 5
MAX_SEARCH_K: Final[int] = 50
SearchMode = Literal["vector", "hybrid"]

# Query rewrite path chosen before search:
# - "passthrough": short queries (< 6 words), disabled transform, or LLM fallback; searches the original query as-is.
# - "expansion": single-topic queries (6-24 words); generates 1-4 paraphrases fused with RRF to reward consensus.
# - "decomposition": long (>= 25 words) or multi-part queries; splits into 1-4 topic sub-queries fused round-robin.
TransformStrategy = Literal["passthrough", "expansion", "decomposition"]

# Multi-query result merge strategy used by SemanticRetriever.search_by_queries:
# - "rrf": Reciprocal Rank Fusion; used for "expansion" so chunks ranking high across paraphrases rise to the top.
# - "round_robin": position-by-position interleaving; used for "decomposition" and RagEstimator so every topic gets top slots.
FusionStrategy = Literal["rrf", "round_robin"]

# Document-type routing tier recorded in SearchResponse.routing_level:
# - "none": Routing disabled and no filters.document_types supplied; runs one unfiltered query across all rows.
# - "explicit": Caller supplied filters.document_types directly (bypassing rules and the LLM classifier).
# - "rules": Level 1 deterministic English regex rules matched one or more document types.
# - "classifier": Level 2 LLM classifier selected target document types with a short justification.
# - "fallback": No rule or classifier signal resolved (or credentials were missing); searches all document types.
RoutingLevel = Literal["none", "explicit", "rules", "classifier", "fallback"]


class SearchFilters(BaseModel):
    """
    Optional structured metadata filters constraining semantic search candidates.

    Omit any field or pass null to match all values.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_types: list[DocumentType] | None = Field(
        default=None,
        min_length=1,
        description="Filter by one or more document types ('historical_budget', 'meeting_transcript', or 'technical_doc'). Omit or pass null to match any document type.",
    )
    chunk_types: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Filter by one or more chunk categories (for example, ['budget_component']). Omit or pass null to match any chunk category.",
    )
    client_sectors: list[Sector] | None = Field(
        default=None,
        min_length=1,
        description="Filter by one or more client industry sectors. Omit or pass null to match any sector.",
    )
    complexity: Complexity | None = Field(
        default=None,
        description="Filter by component complexity level.",
    )
    country: str | None = Field(
        default=None,
        min_length=1,
        description="Filter by client country code (for example, 'ES').",
    )
    main_technology: str | None = Field(
        default=None,
        min_length=1,
        description="Filter by primary technology stack.",
    )
    tech_stack: list[str] | None = Field(
        default=None,
        min_length=1,
        description="Filter by one or more component technology stack tags (matches chunks containing any specified technology). Omit or pass null to match any technology stack.",
    )
    year_min: int | None = Field(
        default=None,
        ge=2000,
        le=2100,
        description="Inclusive lower bound for project year (set equal to year_max for an exact year).",
    )
    year_max: int | None = Field(
        default=None,
        ge=2000,
        le=2100,
        description="Inclusive upper bound for project year (set equal to year_min for an exact year).",
    )

    @model_validator(mode="after")
    def _validate_constraints(self) -> Self:
        """
        Enforce cross-field range and list element invariants.

        :return: Validated ``SearchFilters`` instance.
        :raises ValueError: When ``year_min > year_max``, or ``chunk_types`` or ``tech_stack`` contains a blank string.
        """
        if self.year_min is not None and self.year_max is not None and self.year_min > self.year_max:
            raise ValueError("year_min must be less than or equal to year_max.")
        for field_name in ("chunk_types", "tech_stack"):
            values = getattr(self, field_name)
            if values is not None and any(not item.strip() for item in values):
                raise ValueError(f"{field_name} entries cannot be empty.")
        return self

    def active_field_names(self) -> tuple[str, ...]:
        """
        Return a sorted tuple of filter field names whose values are not ``None``.

        :return: Sorted tuple of active filter field names (empty when no filters are set).
        """
        # Return sorted field names only (never values) so empty `filters: {}` behaves like `None` and telemetry stays PII-safe.
        return tuple(sorted(name for name in type(self).model_fields if getattr(self, name) is not None))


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
    mode: SearchMode = Field(
        default="vector",
        description="Retrieval strategy: 'vector' for dense semantic similarity or 'hybrid' for semantic plus full-text rank fusion.",
    )
    rerank: StrictBool | None = Field(
        default=None,
        description="Optional per-request cross-encoder reranking toggle; null inherits the server default.",
    )
    transform: StrictBool | None = Field(
        default=None,
        description="Optional per-request query transformation toggle; null inherits the server default.",
    )
    routing: StrictBool | None = Field(
        default=None,
        description="Optional per-request document-type routing toggle; null inherits the server default.",
    )
    temporal_decay: StrictBool | None = Field(
        default=None,
        description="Optional per-request temporal recency decay toggle; null inherits the server default.",
    )
    distance_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=2.0,
        description="Optional maximum cosine distance cutoff (0.0-2.0) overriding the default threshold.",
    )
    max_chunks_per_document: int | None = Field(
        default=None,
        ge=1,
        le=MAX_SEARCH_K,
        description="Optional maximum chunks per parent document during initial diversity selection (1-50).",
    )
    filters: SearchFilters | None = Field(
        default=None,
        description="Optional metadata filters constraining search candidates.",
    )


class SearchResult(BaseModel):
    """Single ranked chunk match returned by ``POST /api/v1/search``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chunk_id: int = Field(ge=1, description="Unique identifier of the matched chunk.")
    document_id: int = Field(ge=1, description="Identifier of the parent document.")
    chunk_type: str = Field(min_length=1, description="Category of the matched chunk.")
    content: str = Field(min_length=1, description="Text content of the matched chunk.")
    document_type: DocumentType = Field(
        description="Document type of the parent source document.",
    )
    # Behavior across SearchMode:
    # - mode="vector": results are ordered by ascending cosine distance (lower is closer; tiny negative floats
    #   like -1e-16 can occur from rounding on identical vectors), and `score` is always None.
    # - mode="hybrid": results are ordered by descending RRF `score` (higher is better); `distance` is populated
    #   when the chunk appeared in the vector candidate leg and None for lexical-only hits outside that pool.
    distance: float | None = Field(
        default=None,
        description="Cosine distance between query and chunk embeddings, or null when matched solely by full-text search.",
    )
    # Populated only in mode="hybrid" (higher = stronger combined vector + lexical rank); always None in mode="vector".
    score: float | None = Field(
        default=None,
        description="Reciprocal Rank Fusion (RRF) score in hybrid mode (higher is more relevant), or null in vector mode.",
    )
    # Populated only when cross-encoder reranking runs on the candidate pool (higher = more relevant); otherwise None.
    rerank_score: float | None = Field(
        default=None,
        description="Cross-encoder relevance score assigned during reranking (higher is more relevant), or null when skipped.",
    )
    # Populated only when temporal decay scores the candidate pool (higher = more relevant); otherwise None.
    final_score: float | None = Field(
        default=None,
        description="Normalized relevance score after temporal recency weighting (higher is more relevant), or null when temporal decay is disabled.",
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Structured metadata attached to the chunk.")
    source_path: str | None = Field(
        default=None,
        description="Canonical provenance identifier of the parent source document.",
    )
    document_metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Document-level attributes associated with the parent source.",
    )


class SearchResponse(BaseModel):
    """Response envelope returned by ``POST /api/v1/search``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, description="Normalized query string executed by the retriever.")
    k: int = Field(ge=1, le=MAX_SEARCH_K, description="Requested maximum result count.")
    mode: SearchMode = Field(default="vector", description="Retrieval strategy executed for this response.")
    search_time_ms: int = Field(ge=0, description="End-to-end search latency in milliseconds.")
    routing_level: RoutingLevel = Field(
        default="none",
        description="Routing tier that resolved target document types ('none', 'explicit', 'rules', 'classifier', or 'fallback').",
    )
    document_types_searched: list[DocumentType] = Field(
        default_factory=list,
        description="Target document types searched for this response; empty when routing did not narrow document types.",
    )
    routing_reason: str = Field(
        default="",
        description="Short explanation of the document-type routing decision, or empty string when skipped.",
    )
    routing_time_ms: int = Field(
        default=0,
        ge=0,
        description="Time spent routing the query across document types in milliseconds.",
    )
    transform_technique_used: TransformStrategy = Field(
        default="passthrough",
        description="Query transformation strategy executed before retrieval.",
    )
    sub_queries: list[str] = Field(
        default_factory=list,
        description="Sub-queries executed when transformation ran; empty list on passthrough.",
    )
    transform_time_ms: int = Field(
        default=0,
        ge=0,
        description="Time spent transforming the query in milliseconds.",
    )
    embedding_time_ms: int = Field(default=0, ge=0, description="Time spent generating query embeddings in milliseconds.")
    db_time_ms: int = Field(default=0, ge=0, description="Time spent executing retrieval queries in milliseconds.")
    reranked: bool = Field(default=False, description="True when cross-encoder reranking scored the recalled candidates.")
    rerank_time_ms: int = Field(default=0, ge=0, description="Time spent scoring candidates with the cross-encoder in milliseconds.")
    temporal_decay_applied: bool = Field(
        default=False,
        description="True when temporal recency weighting scored and ordered the returned candidates.",
    )
    filtered_candidates: dict[str, int] | None = Field(
        default=None,
        description="Pre-threshold candidate counts matching active metadata filters per searched scope, or null when no filters were active.",
    )
    low_confidence: bool = Field(
        default=False,
        description="True when no chunks qualified under the active threshold and filters.",
    )
    results: list[SearchResult] = Field(
        default_factory=list,
        description="Ranked chunk matches ordered by ascending cosine distance in vector mode or descending RRF score in hybrid mode.",
    )
