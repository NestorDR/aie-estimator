# src/aie_estimator/dependencies/__init__.py
"""Public Composition Root facade for FastAPI dependency factories.

Re-exports the domain-aligned dependency factories from ``common_dependencies``,
``persistence_dependencies``, ``rag_dependencies``, ``estimations_dependencies``, and
``ingestion_dependencies`` so routers, scripts, and tests import from one stable package
boundary without coupling to internal submodule layout.
"""

# --- App modules ---
from aie_estimator.dependencies.common_dependencies import (
    get_anthropic_client as get_anthropic_client,
    get_openai_client as get_openai_client,
    get_settings as get_settings,
)
from aie_estimator.dependencies.estimations_dependencies import (
    get_boss as get_boss,
    get_caller_tier as get_caller_tier,
    get_compression_policy as get_compression_policy,
    get_critic as get_critic,
    get_estimation_service as get_estimation_service,
    get_exact_cache as get_exact_cache,
    get_semantic_cache as get_semantic_cache,
    get_session_store as get_session_store,
)
from aie_estimator.dependencies.ingestion_dependencies import (
    get_catalog as get_catalog,
    get_filesystem_loader as get_filesystem_loader,
    get_parser_registry as get_parser_registry,
    get_pii_analyzer as get_pii_analyzer,
    get_pii_pseudonymizer as get_pii_pseudonymizer,
)
from aie_estimator.dependencies.persistence_dependencies import (
    get_db_pool as get_db_pool,
    get_jobs_repository as get_jobs_repository,
    get_mappings_repository as get_mappings_repository,
    get_quarantined_records_repository as get_quarantined_records_repository,
    get_vector_store_repository as get_vector_store_repository,
)
from aie_estimator.dependencies.rag_dependencies import (
    get_chunker_registry as get_chunker_registry,
    get_embedder as get_embedder,
    get_idempotency_store as get_idempotency_store,
    get_query_reformulator as get_query_reformulator,
    get_query_router as get_query_router,
    get_query_transformer as get_query_transformer,
    get_rag_estimator as get_rag_estimator,
    get_rag_ingestor as get_rag_ingestor,
    get_rate_limiter as get_rate_limiter,
    get_reranker as get_reranker,
    get_semantic_retriever as get_semantic_retriever,
    require_estimate_rate_limit as require_estimate_rate_limit,
    require_retrieval_rate_limit as require_retrieval_rate_limit,
)
