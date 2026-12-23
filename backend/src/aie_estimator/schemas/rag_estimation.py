# src/aie_estimator/schemas/rag_estimation.py
"""
Strict Pydantic v2 data contracts for grounded RAG software estimation.

Models hours-based grounded ``Estimate`` outputs, citation and assumption records,
and context-assembly envelopes (``AssembleResult``) with ``extra="forbid"`` and
whitespace stripping so malformed LLM outputs fail at the schema boundary.
"""

# --- Python Standard Library ---
from typing import Literal, Self

# --- Third Party Libraries ---
from pydantic import BaseModel, ConfigDict, Field, model_validator

# --- App modules ---
from aie_estimator.schemas.search import DEFAULT_SEARCH_K, SearchMode, SearchResult


class SourceCitation(BaseModel):
    """Reference linking part of the estimate back to one retrieved historical budget chunk."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chunk_id: int = Field(ge=1, description="Identifier of the cited historical reference chunk.")
    relevance: Literal["high", "medium", "low"] = Field(
        description="How strongly this reference supports the estimate.",
    )
    used_for: str = Field(min_length=1, description="Summary of what this reference contributed.")


class Assumption(BaseModel):
    """An assumption covering a project need that was not found in the retrieved historical budgets."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    description: str = Field(
        min_length=1,
        description="Something assumed because no retrieved historical budget covers it.",
    )
    impact: Literal["high", "medium", "low"] = Field(
        description="Expected effort or risk impact if the assumption changes.",
    )
    rationale: str = Field(min_length=1, description="Reason this assumption was necessary.")


class SourceReference(BaseModel):
    """Line-level citation tying one task back to a retrieved chunk, its parent document, and verbatim text."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    chunk_id: int = Field(ge=1, description="Identifier of the cited historical reference chunk.")
    document_id: int = Field(
        ge=1,
        description="Identifier of the parent historical document containing the cited chunk.",
    )
    evidence: str = Field(
        min_length=1,
        description="Verbatim text snippet quoted from the cited chunk supporting this task.",
    )


class TaskItem(BaseModel):
    """One work task inside a module, with its grounded status, estimated hours, and verbatim evidence references."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Concise name of the engineering task.")
    description: str | None = Field(default=None, description="Optional one-line task scope.")
    estimated_hours: int | None = Field(
        default=None,
        ge=0,
        description="Estimated effort for this task in hours, or null when ungrounded.",
    )
    grounded: bool = Field(
        default=False,
        description="Whether this task is directly supported by retrieved historical references.",
    )
    sources: list[SourceReference] = Field(
        default_factory=list,
        description="Per-line historical evidence references supporting this task.",
    )

    @model_validator(mode="after")
    def _validate_grounding_integrity(self) -> Self:
        """
        Enforce strict separation between grounded tasks and ungrounded abstentions.

        :return: Validated ``TaskItem`` instance.
        :raises ValueError: If a grounded task lacks sources or hours, or an ungrounded task carries them.
        """
        if self.grounded:
            # Grounded tasks must name at least one source chunk and a concrete hour number.
            if not self.sources:
                raise ValueError("Grounded tasks must include at least one SourceReference.")
            if self.estimated_hours is None:
                raise ValueError("Grounded tasks must include non-null estimated_hours.")
            return self

        # Ungrounded tasks represent abstentions and must never carry invented hours or partial citations.
        if self.sources:
            raise ValueError("Ungrounded tasks must have empty sources.")
        if self.estimated_hours is not None:
            raise ValueError("Ungrounded tasks must have null estimated_hours.")
        return self


class WorkModule(BaseModel):
    """A group of related tasks in the estimate (for example, 'Authentication' or 'Checkout')."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Functional delivery module name.")
    description: str | None = Field(default=None, description="Optional module scope summary.")
    tasks: list[TaskItem] = Field(
        default_factory=list,
        description="Tasks belonging to this module.",
    )


class Estimate(BaseModel):
    """Effort estimate in hours based on retrieved historical budget chunks."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    total_estimated_hours: int | None = Field(
        default=None,
        ge=1,
        description="Total estimated effort in hours, or null when confidence is insufficient.",
    )
    modules: list[WorkModule] = Field(
        default_factory=list,
        description="Functional modules and task breakdowns.",
    )
    duration_weeks: int | None = Field(
        default=None,
        ge=1,
        description="Estimated calendar duration in weeks, or null when confidence is insufficient.",
    )
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="Historical references cited by this estimate.",
    )
    assumptions: list[Assumption] = Field(
        default_factory=list,
        description="Assumptions made for requirements not covered by the retrieved historical budgets.",
    )
    confidence: Literal["high", "medium", "low", "insufficient"] = Field(
        description="How well the retrieved past budgets support this estimate ('high', 'medium', 'low', or 'insufficient').",
    )
    reasoning: str = Field(
        min_length=1,
        description="Explanation of how the estimate was derived from the references.",
    )
    insufficient_context_explanation: str | None = Field(
        default=None,
        description="Explanation of missing evidence when confidence is insufficient.",
    )


LineCitationStatus = Literal["grounded", "dangling", "insufficient"]


class LineCitation(BaseModel):
    """Verification outcome for a single task line inside an ``Estimate``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    module_name: str = Field(min_length=1, description="Name of the module containing the audited task.")
    task_name: str = Field(min_length=1, description="Name of the audited task line.")
    status: LineCitationStatus = Field(
        description="Verification status for this task line ('grounded', 'dangling', or 'insufficient').",
    )
    cited_chunk_ids: list[int] = Field(
        default_factory=list,
        description="Historical chunk identifiers cited by this task line.",
    )
    missing_chunk_ids: list[int] = Field(
        default_factory=list,
        description="Cited chunk identifiers absent from the retrieved context.",
    )


class CitationReport(BaseModel):
    """Aggregate citation audit across all task lines and top-level references in an ``Estimate``."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    total_lines: int = Field(ge=0, description="Total number of task lines audited across all modules.")
    grounded_lines: int = Field(
        ge=0,
        description="Count of grounded task lines whose citations all resolved to retrieved chunks.",
    )
    dangling_lines: int = Field(
        ge=0,
        description="Count of grounded task lines citing at least one missing chunk identifier.",
    )
    insufficient_lines: int = Field(
        ge=0,
        description="Count of task lines marked ungrounded due to insufficient evidence.",
    )
    verified_citations: list[int] = Field(
        default_factory=list,
        description="Sorted unique chunk identifiers verified against the retrieved context.",
    )
    dangling_citations: list[int] = Field(
        default_factory=list,
        description="Sorted unique cited chunk identifiers absent from the retrieved context.",
    )
    lines: list[LineCitation] = Field(
        default_factory=list,
        description="Per-task citation verification records in module and task order.",
    )


class AssembleResult(BaseModel):
    """The XML context string built for the LLM, plus which chunks fit inside the input token limit and how many were dropped."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    context_block: str = Field(description="XML <source> blocks joined together as the LLM input context.")
    kept_chunks: list[SearchResult] = Field(
        default_factory=list,
        description="Chunks that fit inside the input token limit, in the exact order they appear in context_block.",
    )
    dropped_count: int = Field(
        ge=0,
        description="Number of retrieved chunks dropped because adding them would exceed the input token limit.",
    )
    token_count: int = Field(
        ge=0,
        description="BPE (Byte Pair Encoding) token count of the assembled context block.",
    )


class RagEstimationResult(BaseModel):
    """Detailed RAG estimation outcome pairing the validated ``Estimate`` with its kept chunks and citation audit."""

    model_config = ConfigDict(extra="forbid")

    estimate: Estimate = Field(description="Validated hours-based effort estimate returned by the pipeline.")
    kept_chunks: list[SearchResult] = Field(
        default_factory=list,
        description="Ordered historical chunks passed to the LLM, or empty when short-circuited or cached.",
    )
    citation_report: CitationReport | None = Field(
        default=None,
        description="Post-generation line-level citation report, or null when LLM generation was skipped or cached.",
    )


class EstimateFromTranscriptRequest(BaseModel):
    """Request payload for generating a grounded effort estimate from a client transcript."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    # str_strip_whitespace=True runs before min_length=1, so blank transcripts fail at the boundary with HTTP 422.
    transcript: str = Field(
        min_length=1,
        description="Raw client meeting transcript or project requirements text.",
    )
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9._-]+$",
        description=(
            "Optional caller-supplied key to safely replay identical estimation requests "
            "(1-128 characters using ASCII letters, digits, '.', '_', or '-')."
        ),
    )

    # In general, the following properties should be a design decision. However, they are provided as optional parameters
    # to allow for analytical flexibility within the RAG pipeline during this learning project.
    # TODO: Once the RAG pipeline has matured, these input parameters should be removed from the request payload.
    k: int = Field(
        default=DEFAULT_SEARCH_K,
        ge=1,
        le=20,
        description="Maximum number of historical reference chunks to retrieve (1-20).",
    )
    mode: SearchMode = Field(
        default="vector",
        description="Retrieval strategy: 'vector' for dense similarity or 'hybrid' for semantic plus lexical rank fusion.",
    )
