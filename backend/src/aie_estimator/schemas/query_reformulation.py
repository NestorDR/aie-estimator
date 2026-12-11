# src/aie_estimator/schemas/query_reformulation.py
"""
Strict Pydantic v2 data contracts for RAG query reformulation.

Models the structured ``EstimationQuery`` brief extracted from raw client
transcripts and the ``ReformulationResult`` envelope returned to downstream
retrieval stages. Enforces ``extra="forbid"`` and whitespace stripping so
malformed LLM outputs fail loudly at the schema boundary.
"""

# --- Python Standard Library ---
from typing import Final, Literal

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field

# --- App modules ---
from aie_estimator.schemas.search import SearchFilters

MAX_QUERY_CAPABILITIES: Final[int] = 8
QueryScale = Literal["pilot", "small", "medium", "large", "unknown"]


class EstimationQuery(BaseModel):
    """Structured software project brief distilled from a raw client transcript."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    function: str = Field(
        min_length=1,
        description="Concise summary of the core software system or product to build.",
    )
    capabilities: list[str] = Field(
        default_factory=list,
        max_length=MAX_QUERY_CAPABILITIES,
        description="Up to 8 distinct functional capabilities or modules requested.",
    )
    technologies: list[str] = Field(
        default_factory=list,
        description="Technologies, frameworks, or platforms explicitly requested.",
    )
    sector: str | None = Field(
        default=None,
        description="Client industry vertical if explicitly stated.",
    )
    scale: QueryScale = Field(
        default="unknown",
        description="Coarse project scale bucket if stated, otherwise 'unknown'.",
    )
    country: str | None = Field(
        default=None,
        description="Target country or geographic market if explicitly stated.",
    )
    regulations: list[str] = Field(
        default_factory=list,
        description="Compliance or regulatory frameworks explicitly mentioned.",
    )
    constraints: list[str] = Field(
        default_factory=list,
        description="Explicit timeline, budget, team, or operational constraints.",
    )


class ReformulationResult(BaseModel):
    """Output envelope produced by query reformulation for downstream retrieval."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: EstimationQuery = Field(
        description="Structured project brief extracted from the raw transcript.",
    )
    search_text: str = Field(
        min_length=1,
        description="Unified search text composed from grounded project fields.",
    )
    sub_queries: list[str] = Field(
        min_length=1,
        description="Ordered retrieval queries (per-capability when multiple exist, otherwise the primary search text).",
    )
    filters: SearchFilters | None = Field(
        default=None,
        description="Conservative metadata filters derived from grounded fields, or null when none apply.",
    )
    used_fallback: bool = Field(
        default=False,
        description="Whether degraded single-query rewrite fallback was used after primary extraction failed.",
    )
    model: str | None = Field(
        default=None,
        description="Model identifier reported by the LLM provider for the reformulation call.",
    )
    cost_usd: float | None = Field(
        default=None,
        ge=0.0,
        description="Estimated LLM call cost in USD, if reported by the provider.",
    )
