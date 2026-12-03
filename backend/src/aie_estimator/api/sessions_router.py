# src/aie_estimator/api/sessions_router.py

# --- Python Standard Library ---
from typing import Annotated, Final

# --- Third Party Libraries ---
from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from fastapi.exceptions import RequestValidationError
from openai import AsyncOpenAI
from pydantic import StringConstraints
import structlog

# --- App modules ---
from aie_estimator.dependencies import (
    get_boss,
    get_caller_tier,
    get_compression_policy,
    get_critic,
    get_session_store,
)
from aie_estimator.domain.acb_orchestrator_service import run_session_estimation_acb
from aie_estimator.domain.session_turns_service import run_session_estimation
from aie_estimator.foundation.attachments.extractor import validate_attachment_count
from aie_estimator.foundation.guardrails.input import get_moderation_client
from aie_estimator.foundation.llm import GenerationOptions
from aie_estimator.generation.agentic.boss import Boss
from aie_estimator.generation.agentic.critic import Critic
from aie_estimator.generation.conversation.compression.policy import CompressionPolicy
from aie_estimator.generation.conversation.store import SessionStore
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.model_catalog import ProviderMode, resolve_engine_model
from aie_estimator.schemas.acb import ACBResponse
from aie_estimator.schemas.estimations import DetailLevel, EstimationResponse, OutputFormat, ProjectType
from aie_estimator.schemas.sessions import CreateSessionResponse, SessionInfoResponse

log: Final[structlog.stdlib.BoundLogger] = structlog.get_logger()

router = APIRouter(
    prefix="/api/v1/sessions",
    tags=["Sessions"],
)


@router.post(
    "",
    response_model=CreateSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create conversational estimation session",
    description="Provision an empty in-memory conversational estimation session and return its UUID v4 identifier.",
)
async def create_session(
        store: SessionStore = Depends(get_session_store),
) -> CreateSessionResponse:
    """
    Create a new empty conversational estimation session.

    :param store: Injected ``SessionStore`` singleton.

    :return: Response payload containing the newly generated ``session_id``.
    """
    session = store.create()
    log.info("session_created", session_id=session.session_id)
    return CreateSessionResponse(session_id=session.session_id)


@router.get(
    "/{session_id}",
    response_model=SessionInfoResponse,
    status_code=status.HTTP_200_OK,
    summary="Inspect conversational session state",
    description="Return current sliding-window message count, distilled project metadata, and timestamps for a session.",
)
async def get_session(
        session_id: str,
        store: SessionStore = Depends(get_session_store),
) -> SessionInfoResponse:
    """
    Inspect an active conversational session by identifier.

    :param session_id: Target session UUID string.
    :param store: Injected ``SessionStore`` singleton.

    :return: Inspection payload with window metrics, metadata, and UTC lifecycle timestamps.
    """
    session = store.get_or_404(session_id)
    summary = session.history.summary
    return SessionInfoResponse(
        session_id=session.session_id,
        turn_index=session.turn_index,
        message_count=len(session.history.messages),
        max_turns=session.history.max_turns,
        has_summary=bool(summary),
        summary_chars=len(summary) if summary else 0,
        summary=summary,
        anchors_count=len(session.history.anchors),
        anchors=[message.content for message in session.history.anchors],
        metadata=session.metadata,
        last_tier=Tier(session.last_tier) if session.last_tier else None,
        last_tier_rule=session.last_tier_rule,
        last_turn_observed=session.last_turn_observed,
        created_at=session.created_at,
        last_accessed_at=session.last_accessed_at,
    )


@router.post(
    "/{session_id}/estimate",
    response_model=EstimationResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate conversational session estimation",
    description=(
            "Execute a multi-turn estimation turn inside an active session using multipart/form-data fields "
            "and optional file attachments (.pdf, .docx, .md, .txt)."
    ),
)
async def estimate_in_session(
        session_id: str,
        transcript: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=2000), Form()],
        project_type: Annotated[ProjectType, Form()],
        detail_level: Annotated[DetailLevel, Form()],
        output_format: Annotated[OutputFormat, Form()],
        model: Annotated[str | None, Form()] = None,
        engine: Annotated[ProviderMode, Form()] = "litellm",
        tier: Annotated[Tier | None, Form()] = None,
        attachments: Annotated[list[UploadFile] | None, File()] = None,
        caller_tier: Tier | None = Depends(get_caller_tier),
        store: SessionStore = Depends(get_session_store),
        compression_policy: CompressionPolicy = Depends(get_compression_policy),
        moderation_client: AsyncOpenAI | None = Depends(get_moderation_client),
) -> EstimationResponse:
    """
    Execute a multi-turn software project estimation turn within an existing session.

    :param session_id: Target session UUID string.
    :param transcript: Current turn user transcript (20 to 2,000 characters after trimming).
    :param project_type: Target project category.
    :param detail_level: Granularity level for the estimation breakdown.
    :param output_format: Presentation format for the response text.
    :param model: Optional catalog model or profile alias override.
    :param engine: Provider dispatch mode (``"litellm"`` or ``"native"``).
    :param tier: Optional explicit stakeholder tier override.
    :param attachments: Optional list of uploaded specification files (up to 5 files).
    :param caller_tier: Optional trusted stakeholder tier parsed from HTTP headers.
    :param store: Injected ``SessionStore`` singleton.
    :param compression_policy: Injected ``CompressionPolicy`` orchestrator.
    :param moderation_client: Optional ``AsyncOpenAI`` client for moderation guardrails.

    :return: Generated estimation payload with tier, prompt version, and telemetry metadata.
    """
    resolved_model = _resolve_session_model(engine, model)
    session = store.get_or_404(session_id)
    raw_attachments = await _read_session_attachments(attachments)

    log.info(
        "session_estimation_request_received",
        session_id=session_id,
        model=resolved_model,
        engine=engine,
        tier_override=tier.value if tier else None,
        caller_tier=caller_tier.value if caller_tier else None,
        attachment_count=len(raw_attachments),
    )

    result = await run_session_estimation(
        session=session,
        transcript=transcript,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
        compression_policy=compression_policy,
        opts=GenerationOptions(model=resolved_model, engine=engine),
        attachments=raw_attachments,
        caller_tier=caller_tier,
        tier_override=tier,
        moderation_client=moderation_client,
    )

    return EstimationResponse.model_validate(result)


def _resolve_session_model(engine: ProviderMode, model: str | None) -> str:
    """
    Resolve and validate the session estimation model against the selected engine.

    :param engine: Target execution engine (``"litellm"`` or ``"native"``).
    :param model: Optional form model override.

    :return: Validated model or logical profile identifier.
    :raises RequestValidationError: If ``model`` is incompatible with ``engine``.
    """
    try:
        return resolve_engine_model(engine, model)
    except ValueError as e:
        raise RequestValidationError(
            [{"type": "value_error", "loc": ("body", "model"), "msg": str(e), "input": model}]
        ) from e


async def _read_session_attachments(attachments: list[UploadFile] | None) -> list[tuple[str, bytes]]:
    """
    Validate attachment count and read uploaded attachment bytes.

    :param attachments: Optional list of uploaded files from the multipart form request.

    :return: List of ``(filename, content_bytes)`` pairs for non-empty filenames.
    :raises AttachmentExtractionError: If the attachment count exceeds the configured limit.
    """
    named_uploads = [(upload.filename, upload) for upload in (attachments or []) if upload.filename]
    validate_attachment_count(len(named_uploads))
    return [(filename, await upload.read()) for filename, upload in named_uploads]


@router.post(
    "/{session_id}/estimate-acb",
    response_model=ACBResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate Actor-Critic-Boss conversational estimation",
    description=(
            "Execute a bounded Actor-Critic-Boss estimation turn inside an active session using "
            "multipart/form-data fields and optional file attachments (.pdf, .docx, .md, .txt)."
    ),
)
async def estimate_in_session_acb(
        session_id: str,
        transcript: Annotated[str, StringConstraints(strip_whitespace=True, min_length=20, max_length=2000), Form()],
        project_type: Annotated[ProjectType, Form()],
        detail_level: Annotated[DetailLevel, Form()],
        output_format: Annotated[OutputFormat, Form()],
        model: Annotated[str | None, Form()] = None,
        engine: Annotated[ProviderMode, Form()] = "litellm",
        tier: Annotated[Tier | None, Form()] = None,
        attachments: Annotated[list[UploadFile] | None, File()] = None,
        caller_tier: Tier | None = Depends(get_caller_tier),
        store: SessionStore = Depends(get_session_store),
        compression_policy: CompressionPolicy = Depends(get_compression_policy),
        moderation_client: AsyncOpenAI | None = Depends(get_moderation_client),
        critic: Critic = Depends(get_critic),
        boss: Boss = Depends(get_boss),
) -> ACBResponse:
    """
    Execute an Actor-Critic-Boss software project estimation turn within an existing session.

    :param session_id: Target session UUID string.
    :param transcript: Current turn user transcript (20 to 2,000 characters after trimming).
    :param project_type: Target project category.
    :param detail_level: Granularity level for the estimation breakdown.
    :param output_format: Presentation format for the response text.
    :param model: Optional catalog model or profile alias override for the Actor.
    :param engine: Provider dispatch mode (``"litellm"`` or ``"native"``).
    :param tier: Optional explicit stakeholder tier override.
    :param attachments: Optional list of uploaded specification files (up to 5 files).
    :param caller_tier: Optional trusted stakeholder tier parsed from HTTP headers.
    :param store: Injected ``SessionStore`` singleton.
    :param compression_policy: Injected ``CompressionPolicy`` orchestrator.
    :param moderation_client: Optional ``AsyncOpenAI`` client for moderation guardrails.
    :param critic: Injected ``Critic`` service.
    :param boss: Injected ``Boss`` orchestrator.

    :return: Generated ``ACBResponse`` with tier estimation, aggregated telemetry, and ``boss_trace``.
    """
    resolved_model = _resolve_session_model(engine, model)
    session = store.get_or_404(session_id)
    raw_attachments = await _read_session_attachments(attachments)

    log.info(
        "session_estimation_acb_request_received",
        session_id=session_id,
        model=resolved_model,
        engine=engine,
        tier_override=tier.value if tier else None,
        caller_tier=caller_tier.value if caller_tier else None,
        attachment_count=len(raw_attachments),
    )

    result = await run_session_estimation_acb(
        session=session,
        transcript=transcript,
        project_type=project_type,
        detail_level=detail_level,
        output_format=output_format,
        compression_policy=compression_policy,
        opts=GenerationOptions(model=resolved_model, engine=engine),
        attachments=raw_attachments,
        caller_tier=caller_tier,
        tier_override=tier,
        critic=critic,
        boss=boss,
        moderation_client=moderation_client,
    )

    return ACBResponse.model_validate(result)
