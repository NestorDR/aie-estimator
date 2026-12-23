# tests/foundation/prompts/test_loader.py

# --- Third Party Libraries ---
from jinja2.exceptions import UndefinedError
import pytest

# --- App modules ---
from aie_estimator.foundation.prompts.loader import (
    _ENV,
    render_critic_prompt,
    render_metadata_extraction_prompt,
    render_query_reformulation_fallback_prompt,
    render_query_reformulation_prompt,
    render_query_routing_prompt,
    render_query_transform_prompt,
    render_rag_estimation_prompt,
    render_tier_estimation_prompt,
    resolve_prompt_version,
)
from aie_estimator.schemas.acb import CriticFeedback, CriticIssue
from aie_estimator.schemas.query_reformulation import EstimationQuery
from aie_estimator.schemas.estimations import (
    BaseTierEstimation,
    ComponentEstimation,
    CostRange,
    DetailLevel,
    DeveloperEstimation,
    DurationRange,
    ExecutiveEstimation,
    HoursRange,
    OutputFormat,
    Phase,
    PmEstimation,
    ProjectType,
    TeamComposition,
)
from aie_estimator.generation.conversation.models import ProjectMetadata
from aie_estimator.generation.conversation.tier_resolver import Tier


def _sample_estimation_result() -> PmEstimation:
    """Build a minimal valid PmEstimation for metadata extraction prompt tests."""
    return PmEstimation(
        summary="Web SaaS MVP delivery estimate.",
        confidence_pct=85,
        phases=[
            Phase(
                name="Implementation",
                duration_weeks=4,
                cost_eur=10_000,
                summary="Build backend API and frontend client.",
            ),
        ],
        team_composition=TeamComposition(developers=2, designers=1),
        total_duration_weeks=4,
        total_cost_eur=10_000,
    )


def test_resolve_prompt_version_fallback_to_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GIVEN no explicit version requested or an unconfigured version override
    WHEN resolve_prompt_version is called
    THEN it resolves against get_settings().active_prompt_version and raises ValueError for unknown directories.
    """
    assert resolve_prompt_version(None) == "v3"
    assert resolve_prompt_version("") == "v3"
    assert resolve_prompt_version("v1") == "v1"

    monkeypatch.setenv("ACTIVE_PROMPT_VERSION", "invalid_v")
    with pytest.raises(ValueError, match=r"Invalid prompt version 'invalid_v'"):
        resolve_prompt_version()


@pytest.mark.parametrize(
    ("previous", "expected_snippets", "absent_snippets"),
    [
        (
            ProjectMetadata(),
            ["(empty — this is the first turn)", "Drop Rails and use Node"],
            ["SOC 2 Type II"],
        ),
        (
            ProjectMetadata(
                project_name="Atlas",
                assumed_team_size=4,
                mentioned_technologies=["Rails", "PostgreSQL"],
                agreed_scope="MVP analytics portal",
                explicit_constraints=["SOC 2 Type II"],
                rejected_options=["Microservices"],
            ),
            [
                "- project_name: Atlas",
                "- assumed_team_size: 4",
                "- mentioned_technologies: Rails, PostgreSQL",
                "- agreed_scope: MVP analytics portal",
                "- explicit_constraints: SOC 2 Type II",
                "- rejected_options: Microservices",
            ],
            ["(empty — this is the first turn)"],
        ),
    ],
    ids=["empty_previous_metadata", "populated_six_field_metadata"],
)
def test_render_metadata_extraction_prompt_renders_previous_and_turn_context(
    previous: ProjectMetadata,
    expected_snippets: list[str],
    absent_snippets: list[str],
) -> None:
    """
    GIVEN empty or populated six-field ProjectMetadata and a completed EstimationResult
    WHEN render_metadata_extraction_prompt renders metadata_extraction/v1
    THEN system and user prompts include all expected metadata fields, transcript, and phase breakdown.

    :param previous: Prior ProjectMetadata snapshot.
    :param expected_snippets: Substrings required in the rendered user prompt.
    :param absent_snippets: Substrings that must not appear in the rendered user prompt.
    """
    system_prompt, user_prompt = render_metadata_extraction_prompt(
        transcript="Drop Rails and use Node instead.",
        result=_sample_estimation_result(),
        previous=previous,
    )

    assert "explicit_constraints" in system_prompt
    assert "rejected_options" in system_prompt
    assert "retracted_constraints" in system_prompt
    assert "Implementation (4w, 10000 EUR)" in user_prompt
    for snippet in expected_snippets:
        assert snippet in user_prompt
    for snippet in absent_snippets:
        assert snippet not in user_prompt


def test_render_metadata_extraction_user_template_strict_undefined() -> None:
    """
    GIVEN metadata_extraction/v1/user.j2 rendered directly without required transcript context
    WHEN StrictUndefined evaluates the template
    THEN UndefinedError is raised immediately.
    """
    template = _ENV.get_template("metadata_extraction/v1/user.j2")
    with pytest.raises(UndefinedError, match=r"transcript"):
        template.render(previous=ProjectMetadata(), result=_sample_estimation_result())


@pytest.mark.parametrize(
    ("tier", "candidate_factory", "expected_json_snippet"),
    [
        (
            Tier.DEVELOPER,
            lambda: DeveloperEstimation(
                summary="Developer breakdown for auth and API.",
                confidence_pct=80,
                components=[ComponentEstimation(name="Auth Service", estimated_hours=40)],
                total_hours_range=HoursRange(min_hours=35, max_hours=50),
            ),
            "Auth Service",
        ),
        (
            Tier.PM,
            _sample_estimation_result,
            "total_duration_weeks",
        ),
        (
            Tier.EXECUTIVE,
            lambda: ExecutiveEstimation(
                summary="Executive estimate for B2B portal.",
                confidence_pct=78,
                headline_cost_range=CostRange(min_eur=25000, max_eur=35000),
                headline_duration_range=DurationRange(min_weeks=6, max_weeks=9),
                confidence_level="medium",
                top_three_risks=["SSO scope"],
                go_no_go_recommendation="Go with discovery phase.",
            ),
            "headline_cost_range",
        ),
    ],
)
def test_render_critic_prompt_across_all_tiers(
    tier: Tier,
    candidate_factory: object,
    expected_json_snippet: str,
) -> None:
    """
    GIVEN a candidate estimation for any stakeholder tier
    WHEN render_critic_prompt renders critic/v1 templates
    THEN both system and user prompts render under StrictUndefined with serialized candidate JSON.
    """
    candidate: BaseTierEstimation = candidate_factory()  # type: ignore[operator]
    system_prompt, user_prompt = render_critic_prompt(
        transcript="Build an authenticated B2B portal in 8 weeks.",
        metadata=ProjectMetadata(project_name="Portal", mentioned_technologies=["FastAPI"]),
        tier=tier,
        result=candidate,
    )

    assert "arithmetic_error" in system_prompt
    assert f"<resolved_tier>{tier.value}</resolved_tier>" in user_prompt
    assert expected_json_snippet in user_prompt


def test_render_tier_estimation_prompt_with_and_without_critic_feedback() -> None:
    """
    GIVEN estimation/v3/user.j2 rendered with and without CriticFeedback
    WHEN render_tier_estimation_prompt is invoked
    THEN initial passes omit <critic_feedback> and revision passes include all flagged issues.
    """
    _, initial_user = render_tier_estimation_prompt(
        description="Build an internal reporting tool with RBAC.",
        project_type=ProjectType.INTERNAL_TOOL,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
        tier=Tier.PM,
        version="v3",
    )
    assert "<critic_feedback>" not in initial_user

    feedback = CriticFeedback(
        verdict="needs_iteration",
        issues=[
            CriticIssue(
                category="missing_component",
                severity="major",
                field_path="phases",
                description="RBAC implementation is missing from phases.",
                suggested_fix="Add an RBAC task to the backend phase.",
            )
        ],
        confidence_in_review=85,
    )
    _, revision_user = render_tier_estimation_prompt(
        description="Build an internal reporting tool with RBAC.",
        project_type=ProjectType.INTERNAL_TOOL,
        detail_level=DetailLevel.MEDIUM,
        output_format=OutputFormat.PHASES_TABLE,
        tier=Tier.PM,
        version="v3",
        critic_feedback=feedback,
    )
    assert "<critic_feedback>" in revision_user
    assert "[major] missing_component @ phases" in revision_user
    assert "Add an RBAC task to the backend phase." in revision_user


def test_render_conversation_summary_prompt_renders_prior_and_evicted() -> None:
    """
    GIVEN a prior rolling summary and evicted user/assistant messages
    WHEN render_conversation_summary_prompt is invoked
    THEN system and user prompts render under StrictUndefined with both prior summary and evicted turns.
    """
    from aie_estimator.foundation.prompts.loader import render_conversation_summary_prompt
    from aie_estimator.generation.conversation.models import Message

    system, user = render_conversation_summary_prompt(
        previous_summary="Team agreed on FastAPI backend.",
        evicted=[
            Message(role="user", content="Add PostgreSQL and Redis."),
            Message(role="assistant", content="Added 16 hours for data layer."),
        ],
    )
    assert "conversation summarizer" in system
    assert "Team agreed on FastAPI backend." in user
    assert "[user] Add PostgreSQL and Redis." in user
    assert "[assistant] Added 16 hours for data layer." in user

    _, first_pass_user = render_conversation_summary_prompt(
        previous_summary=None,
        evicted=[Message(role="user", content="Initial scope.")],
    )
    assert "(no previous summary" in first_pass_user


def test_render_query_reformulation_prompt_and_fallback() -> None:
    """
    GIVEN a raw client meeting transcript
    WHEN render_query_reformulation_prompt and render_query_reformulation_fallback_prompt are invoked
    THEN primary and fallback templates render under StrictUndefined with no-speculation rules and transcript content.
    """
    transcript = "We need a FastAPI billing portal for ecommerce in Spain with GDPR."
    system_prompt, user_prompt = render_query_reformulation_prompt(transcript=transcript)
    assert "EstimationQuery" in system_prompt
    assert "Never invent" in system_prompt
    assert "<client_transcript>" in user_prompt
    assert transcript in user_prompt

    fallback_system, fallback_user = render_query_reformulation_fallback_prompt(transcript=transcript)
    assert "single concise" in fallback_system
    assert "Never invent" in fallback_system
    assert fallback_user == user_prompt


def test_render_query_reformulation_user_template_strict_undefined() -> None:
    """
    GIVEN query_reformulation/v1/user.j2 rendered directly without required transcript context
    WHEN StrictUndefined evaluates the template
    THEN UndefinedError is raised immediately.
    """
    template = _ENV.get_template("query_reformulation/v1/user.j2")
    with pytest.raises(UndefinedError, match=r"transcript"):
        template.render()


def test_render_rag_estimation_prompt_initial_and_correction() -> None:
    """
    GIVEN a structured EstimationQuery, assembled XML context_block, and optional correction_feedback
    WHEN render_rag_estimation_prompt is called with default version
    THEN rag_estimation/v2 enforces per-line SourceReference and grounded=false abstention, and user.j2 includes <correction> only on retry.
    """
    query = EstimationQuery(
        function="E-commerce checkout API",
        capabilities=["Stripe payment flow"],
        sector="ecommerce",
    )
    context_block = '<source chunk_id="12" document_id="3" chunk_type="budget_component">Stripe gateway: 40h</source>'

    system_prompt, initial_user = render_rag_estimation_prompt(
        structured_query=query,
        context_block=context_block,
    )
    assert "ONLY from <source>" in system_prompt
    assert "SourceReference" in system_prompt
    assert "document_id" in system_prompt
    assert "evidence" in system_prompt
    assert "grounded: false" in system_prompt
    assert '`confidence`: `"insufficient"`' in system_prompt
    assert "<project_brief>" in initial_user
    assert "E-commerce checkout API" in initial_user
    assert "<sources>" in initial_user
    assert context_block in initial_user
    assert "<correction>" not in initial_user

    _, retry_user = render_rag_estimation_prompt(
        structured_query=query,
        context_block=context_block,
        correction_feedback="Remove fabricated chunk_id values [999].",
    )
    assert "<project_brief>" in retry_user
    assert "<sources>" in retry_user
    assert "<correction>" in retry_user
    assert "Remove fabricated chunk_id values [999]." in retry_user


def test_render_rag_estimation_prompt_version_selection_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    GIVEN explicit version='v1' and an unknown version='v99' with active_prompt_version='v3'
    WHEN render_rag_estimation_prompt is called
    THEN version='v1' renders v1 templates and version='v99' raises ValueError without consulting active_prompt_version.

    :param monkeypatch: Pytest fixture to mutate environment variables cleanly.
    """
    monkeypatch.setenv("ACTIVE_PROMPT_VERSION", "v3")
    query = EstimationQuery(
        function="E-commerce checkout API",
        capabilities=["Stripe payment flow"],
        sector="ecommerce",
    )
    context_block = '<source chunk_id="12" document_id="3" chunk_type="budget_component">Stripe gateway: 40h</source>'

    v1_system, v1_user = render_rag_estimation_prompt(
        structured_query=query,
        context_block=context_block,
        version="v1",
    )
    assert "ONLY from <source>" in v1_system
    assert "SourceReference" not in v1_system
    assert "<project_brief>" in v1_user

    with pytest.raises(ValueError, match=r"Invalid prompt version 'v99' for use case 'rag_estimation'"):
        render_rag_estimation_prompt(
            structured_query=query,
            context_block=context_block,
            version="v99",
        )


@pytest.mark.parametrize("template_path", ["rag_estimation/v1/user.j2", "rag_estimation/v2/user.j2"])
def test_render_rag_estimation_user_template_strict_undefined(template_path: str) -> None:
    """
    GIVEN rag_estimation user templates rendered directly without required context variables
    WHEN StrictUndefined evaluates the template
    THEN UndefinedError is raised immediately.

    :param template_path: Template path relative to foundation/prompts/.
    """
    template = _ENV.get_template(template_path)
    with pytest.raises(UndefinedError, match=r"project_brief_json"):
        template.render(context_block="", correction_feedback=None)


@pytest.mark.parametrize(
    ("strategy", "expected_snippet"),
    [
        ("expansion", "single-intent"),
        ("decomposition", "self-contained per-topic"),
    ],
    ids=["expansion", "decomposition"],
)
def test_render_query_transform_prompt_renders_strategies(
    strategy: str,
    expected_snippet: str,
) -> None:
    """
    GIVEN a valid query transform strategy, non-blank query, and max_subqueries limit
    WHEN render_query_transform_prompt is invoked
    THEN the matching system template and user template render with max_subqueries, strict rules, and query text.

    :param strategy: Transformation strategy under test.
    :param expected_snippet: Substring confirming the expected system template loaded.
    """
    query = "Build a HIPAA patient portal with OAuth2 SSO and Stripe billing"
    system_prompt, user_prompt = render_query_transform_prompt(
        strategy=strategy,
        query=query,
        max_subqueries=4,
    )
    assert expected_snippet in system_prompt
    assert "4" in system_prompt
    assert "Never invent" in system_prompt
    assert "<search_query>" in user_prompt
    assert query in user_prompt


@pytest.mark.parametrize("bad_strategy", ["passthrough", "unknown", ""], ids=["passthrough", "unknown", "empty"])
def test_render_query_transform_prompt_rejects_unsupported_strategy(bad_strategy: str) -> None:
    """
    GIVEN an unsupported query transform strategy
    WHEN render_query_transform_prompt is invoked
    THEN ValueError is raised.

    :param bad_strategy: Invalid or non-LLM strategy name.
    """
    with pytest.raises(ValueError, match=r"Unsupported query transform strategy"):
        render_query_transform_prompt(strategy=bad_strategy, query="OAuth2 gateway")


@pytest.mark.parametrize(
    ("template_path", "missing_var"),
    [
        ("query_transform/v1/user.j2", "query"),
        ("query_transform/v1/expand_system.j2", "max_subqueries"),
        ("query_transform/v1/decompose_system.j2", "max_subqueries"),
    ],
    ids=["user_missing_query", "expand_missing_max_subqueries", "decompose_missing_max_subqueries"],
)
def test_render_query_transform_templates_strict_undefined(
    template_path: str,
    missing_var: str,
) -> None:
    """
    GIVEN a query_transform/v1 template rendered directly without required context variables
    WHEN StrictUndefined evaluates the template
    THEN UndefinedError is raised immediately.

    :param template_path: Template path relative to foundation/prompts/.
    :param missing_var: Expected missing variable name in the error message.
    """
    template = _ENV.get_template(template_path)
    with pytest.raises(UndefinedError, match=missing_var):
        template.render()


def test_render_query_routing_prompt_and_strict_undefined() -> None:
    """
    GIVEN a non-blank query string
    WHEN render_query_routing_prompt renders query_routing/v1
    THEN system.j2 describes all three document types and user.j2 embeds the query, raising UndefinedError when query is omitted.
    """
    query = "What did we discuss in the kickoff about SAP integration cost?"
    system_prompt, user_prompt = render_query_routing_prompt(query=query)
    for document_type in ("historical_budget", "meeting_transcript", "technical_doc"):
        assert document_type in system_prompt
    assert "<search_query>" in user_prompt
    assert query in user_prompt

    template = _ENV.get_template("query_routing/v1/user.j2")
    with pytest.raises(UndefinedError, match=r"query"):
        template.render()



