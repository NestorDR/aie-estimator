# src/aie_estimator/foundation/prompts/loader.py
"""
Prompts loader and renderer module for software estimation.

This module defines utilities for loading, rendering, and managing Jinja2-based templates for estimation requests.

Template files are located at ``app/prompts/<use_case>/<version>/<role>.j2``.

Versioning allows you to change the prompts by modifying a string at the invocation (``version=“v2”``),
 rather than refactoring the code.
"""

# --- Python Standard Library ---
from pathlib import Path
from typing import Any, Final

# --- Third Party Libraries ---
from jinja2 import Environment, FileSystemLoader, StrictUndefined

# --- App modules ---
from aie_estimator.foundation.prompts.tier_config import TIER_CONFIG
from aie_estimator.schemas.acb import CriticFeedback
from aie_estimator.schemas.estimations import (
    BaseTierEstimation,
    DetailLevel,
    OutputFormat,
    ProjectType,
)
from aie_estimator.schemas.query_reformulation import EstimationQuery
from aie_estimator.generation.conversation.models import Message, ProjectMetadata
from aie_estimator.generation.conversation.tier_resolver import Tier
from aie_estimator.settings import DEFAULT_QUERY_TRANSFORM_MAX_SUBQUERIES, get_settings

_BASE_DIR: Final[Path] = Path(__file__).resolve().parent
_DEFAULT_RAG_ESTIMATION_PROMPT_VERSION: Final[str] = "v2"
_QUERY_TRANSFORM_TEMPLATES: Final[dict[str, str]] = {
    "expansion": "query_transform/v1/expand_system.j2",
    "decomposition": "query_transform/v1/decompose_system.j2",
}

_ENV: Final[Environment] = Environment(
    loader=FileSystemLoader(_BASE_DIR),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    autoescape=False,  # noqa: S701 - Prompts are plain text messages dispatched to LLMs, not HTML in a browser.
    keep_trailing_newline=True,
)


def _enum_value(value: object) -> str:
    """Return the underlying string value for an enum or string-like input."""
    return str(value.value) if hasattr(value, "value") else str(value)


def resolve_prompt_version(
    version: str | None = None,
    use_case: str = "estimation",
) -> str:
    """
    Resolve the prompt version, prioritizing an explicit override or falling back to settings.

    :param version: Optional explicit prompt version override.
    :param use_case: The use case directory name (defaults to "estimation").

    :return: The resolved prompt version identifier.
    :raises ValueError: If the resolved version directory does not exist.
    """
    target_version = version or get_settings().active_prompt_version
    if not (_BASE_DIR / use_case / target_version).is_dir():
        raise ValueError(f"Invalid prompt version '{target_version}' for use case '{use_case}'.")
    return target_version


def render_tier_estimation_prompt(
    *,
    description: str,
    project_type: ProjectType | str,
    detail_level: DetailLevel | str,
    output_format: OutputFormat | str,
    tier: Tier | str,
    version: str | None = None,
    metadata: ProjectMetadata | None = None,
    conversation_summary: str | None = None,
    anchored_turns: list[Message] | None = None,
    critic_feedback: CriticFeedback | None = None,
) -> tuple[str, str]:
    """
    Render tier-specific ``estimation/<version>/<tier>.j2`` and ``user.j2`` templates.

    :param description: Project description or enriched conversational turn transcript.
    :param project_type: Target project domain category.
    :param detail_level: Desired breakdown depth.
    :param output_format: Desired presentation layout.
    :param tier: Resolved stakeholder ``Tier`` selecting the persona template.
    :param version: Optional prompt template version override; defaults to ``active_prompt_version``.
    :param metadata: Optional distilled session ``ProjectMetadata`` for conversational sessions.
    :param conversation_summary: Optional rolling summary of older evicted turns.
    :param anchored_turns: Optional verbatim anchored turns retained across compression.
    :param critic_feedback: Optional structured ``CriticFeedback`` for Actor revision passes.

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for LLM provider dispatch.
    :raises ValueError: If the resolved prompt version or tier is invalid.
    :raises jinja2.exceptions.TemplateNotFound: If templates for the requested version do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    resolved_version = resolve_prompt_version(version)
    tier_config = TIER_CONFIG[tier]
    context: dict[str, Any] = {
        "description": description,
        "project_type": _enum_value(project_type),
        "detail_level": _enum_value(detail_level),
        "output_format": _enum_value(output_format),
        "version": resolved_version,
        "metadata": metadata,
        "conversation_summary": conversation_summary,
        "anchored_turns": anchored_turns or [],
        "critic_feedback": critic_feedback,
    }
    system = _ENV.get_template(f"estimation/{resolved_version}/{tier_config.template}").render(**context)
    user = _ENV.get_template(f"estimation/{resolved_version}/user.j2").render(**context)
    return system, user


def render_metadata_extraction_prompt(
    *,
    transcript: str,
    result: BaseTierEstimation,
    previous: ProjectMetadata,
) -> tuple[str, str]:
    """
    Render system and user prompts for post-turn ``ProjectMetadata`` delta extraction.

    :param transcript: Latest user turn transcript (optionally enriched with attachment text).
    :param result: Validated tier estimation result produced for the latest turn.
    :param previous: Current ``ProjectMetadata`` state prior to this turn's update.

    :return: A tuple of ``(system_prompt, user_prompt)`` ready for structured LLM extraction.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``metadata_extraction/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    system = _ENV.get_template("metadata_extraction/v1/system.j2").render(
        transcript=transcript,
        result=result,
        previous=previous,
    )
    user = _ENV.get_template("metadata_extraction/v1/user.j2").render(
        transcript=transcript,
        result=result,
        previous=previous,
    )
    return system, user


def render_critic_prompt(
    *,
    transcript: str,
    metadata: ProjectMetadata,
    tier: Tier | str,
    result: BaseTierEstimation,
) -> tuple[str, str]:
    """
    Render system and user prompts for structured Critic auditing of a candidate estimation.

    :param transcript: Enriched user turn transcript under evaluation.
    :param metadata: Accumulated session ``ProjectMetadata``.
    :param tier: Resolved stakeholder ``Tier`` for the candidate estimation.
    :param result: Validated candidate tier estimation to audit.

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for structured ``CriticFeedback`` dispatch.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``critic/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    context: dict[str, Any] = {
        "transcript": transcript,
        "metadata": metadata,
        "tier": _enum_value(tier),
        "result_json": result.model_dump_json(indent=2),
    }
    system = _ENV.get_template("critic/v1/system.j2").render(**context)
    user = _ENV.get_template("critic/v1/user.j2").render(**context)
    return system, user


def render_conversation_summary_prompt(
    *,
    previous_summary: str | None,
    evicted: list[Message],
) -> tuple[str, str]:
    """
    Render system and user prompts for cumulative summarization of evicted conversation turns.

    :param previous_summary: Optional prior rolling summary text.
    :param evicted: Chronologically ordered ``Message`` entries evicted from the sliding window.

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for structured LLM summarization.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``conversation_summary/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    context: dict[str, Any] = {
        "previous_summary": previous_summary,
        "evicted": evicted,
    }
    system = _ENV.get_template("conversation_summary/v1/system.j2").render(**context)
    user = _ENV.get_template("conversation_summary/v1/user.j2").render(**context)
    return system, user


def render_query_reformulation_prompt(*, transcript: str) -> tuple[str, str]:
    """
    Render system and user prompts for structured ``EstimationQuery`` transcript reformulation.

    :param transcript: Raw client meeting transcript to distill into a structured search brief.

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for structured LLM extraction.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``query_reformulation/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    system = _ENV.get_template("query_reformulation/v1/system.j2").render()
    user = _ENV.get_template("query_reformulation/v1/user.j2").render(transcript=transcript)
    return system, user


def render_query_reformulation_fallback_prompt(*, transcript: str) -> tuple[str, str]:
    """
    Render fallback system and user prompts for degraded single-sentence query rewriting.

    :param transcript: Raw client meeting transcript to rewrite into a concise English query.

    :return: Tuple of ``(fallback_system_prompt, user_prompt)`` ready for degraded LLM rewriting.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``query_reformulation/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    system = _ENV.get_template("query_reformulation/v1/fallback_system.j2").render()
    user = _ENV.get_template("query_reformulation/v1/user.j2").render(transcript=transcript)
    return system, user


def render_rag_estimation_prompt(
    *,
    structured_query: EstimationQuery,
    context_block: str,
    correction_feedback: str | None = None,
    version: str | None = None,
) -> tuple[str, str]:
    """
    Render system and user prompts for grounded RAG software estimation.

    :param structured_query: Distilled ``EstimationQuery`` project brief.
    :param context_block: Assembled XML ``<source>`` context string.
    :param correction_feedback: Optional validation feedback appended during corrective retry.
    :param version: Optional ``rag_estimation`` template version (defaults to ``"v2"`` without
        consulting ``active_prompt_version``).

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for structured ``Estimate`` dispatch.
    :raises ValueError: If the requested ``rag_estimation`` prompt version directory does not exist.
    :raises jinja2.exceptions.TemplateNotFound: If templates for the resolved version do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    # Default explicitly to v2 rather than Settings.active_prompt_version, which tracks CAG estimation templates.
    target_version = resolve_prompt_version(
        version or _DEFAULT_RAG_ESTIMATION_PROMPT_VERSION,
        use_case="rag_estimation",
    )
    system = _ENV.get_template(f"rag_estimation/{target_version}/system.j2").render()
    user = _ENV.get_template(f"rag_estimation/{target_version}/user.j2").render(
        project_brief_json=structured_query.model_dump_json(indent=2),
        context_block=context_block,
        correction_feedback=correction_feedback,
    )
    return system, user


def render_query_transform_prompt(
    *,
    strategy: str,
    query: str,
    max_subqueries: int = DEFAULT_QUERY_TRANSFORM_MAX_SUBQUERIES,
) -> tuple[str, str]:
    """
    Render system and user prompts for bounded search query transformation.

    :param strategy: Transformation mode (``"expansion"`` or ``"decomposition"``).
    :param query: Raw natural-language search query to rewrite or decompose.
    :param max_subqueries: Maximum number of sub-queries the LLM may emit.

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for structured LLM dispatch.
    :raises ValueError: If ``strategy`` is not ``"expansion"`` or ``"decomposition"``.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``query_transform/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required context parameters are missing during rendering.
    """
    system_template = _QUERY_TRANSFORM_TEMPLATES.get(strategy)
    if system_template is None:
        raise ValueError(
            f"Unsupported query transform strategy '{strategy}'. Expected 'expansion' or 'decomposition'."
        )
    system = _ENV.get_template(system_template).render(max_subqueries=max_subqueries)
    user = _ENV.get_template("query_transform/v1/user.j2").render(query=query)
    return system, user


def render_query_routing_prompt(*, query: str) -> tuple[str, str]:
    """
    Render system and user prompts for closed-set multi-document-type query routing.

    :param query: Raw natural-language search query to route across document types.

    :return: Tuple of ``(system_prompt, user_prompt)`` ready for structured ``RouteClassification`` dispatch.
    :raises jinja2.exceptions.TemplateNotFound: If templates for ``query_routing/v1`` do not exist.
    :raises jinja2.exceptions.UndefinedError: If required ``query`` context is missing during rendering.
    """
    system = _ENV.get_template("query_routing/v1/system.j2").render()
    user = _ENV.get_template("query_routing/v1/user.j2").render(query=query)
    return system, user

