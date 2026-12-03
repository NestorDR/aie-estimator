# src/aie_estimator/dependencies/ingestion_dependencies.py
"""Offline corpus ingestion and PII pseudonymization dependency factories.

Wires catalog loading, filesystem scanning, format parser registries, and Presidio PII
pseudonymization so offline ingestion routes stay isolated from the online estimation path.
"""

# --- Third Party Libraries ---
from fastapi import Depends, Request

# --- App modules ---
from aie_estimator.dependencies.common_dependencies import get_settings
from aie_estimator.dependencies.persistence_dependencies import get_db_pool, get_mappings_repository
from aie_estimator.ingestion.catalog.loader import load_catalog
from aie_estimator.ingestion.catalog.models import DataCatalog
from aie_estimator.ingestion.loaders.filesystem import FileSystemLoader
from aie_estimator.ingestion.parsers.registry import ParserRegistry, default_registry
from aie_estimator.ingestion.pii.analyzer import PiiAnalyzer, PresidioPiiAnalyzer
from aie_estimator.ingestion.pii.mapping_store import PostgresMappingStore
from aie_estimator.ingestion.pii.pseudonymizer import ConsistentPseudonymizer, resolve_pii_salt
from aie_estimator.settings import Settings


def get_catalog(settings: Settings = Depends(get_settings)) -> DataCatalog:
    """
    Load and validate the data-source catalog from disk for each resolution.

    :param settings: Injected application configuration settings.

    :return: Validated DataCatalog snapshot.
    """
    return load_catalog(settings.catalog_path)


def get_filesystem_loader(settings: Settings = Depends(get_settings)) -> FileSystemLoader:
    """
    Construct a FileSystemLoader rooted at ``Settings.ingestion_data_root``.

    :param settings: Injected application configuration settings.

    :return: Configured FileSystemLoader instance.
    """
    return FileSystemLoader(settings.ingestion_data_root)


def get_parser_registry() -> ParserRegistry:
    """
    Return the default ParserRegistry configured with built-in format parsers.

    :return: Configured ParserRegistry instance.
    """
    return default_registry()


def get_pii_analyzer(settings: Settings = Depends(get_settings)) -> PiiAnalyzer:
    """
    Build the configured Presidio-backed ``PiiAnalyzer`` for offline ingestion.

    :param settings: Injected application configuration settings.

    :return: Configured PresidioPiiAnalyzer instance.
    """
    return PresidioPiiAnalyzer(
        spacy_model=settings.pii_spacy_model,
        language=settings.pii_language,
        score_threshold=settings.pii_confidence_threshold,
    )


def get_pii_pseudonymizer(
    request: Request,
    settings: Settings = Depends(get_settings),
) -> ConsistentPseudonymizer | None:
    """
    Build the async ``ConsistentPseudonymizer`` backed by PostgreSQL when PII pseudonymization is enabled.

    Checks ``pii_pseudonymization_enabled`` before constructing the analyzer or resolving the
    database pool so disabled deployments never eagerly load ``spaCy`` models.

    :param request: Incoming FastAPI HTTP request used to resolve the lifespan DB pool.
    :param settings: Injected application configuration settings.

    :return: Configured ConsistentPseudonymizer, or None when disabled in settings.
    """
    if not settings.pii_pseudonymization_enabled:
        return None
    # Resolve analyzer and DB pool lazily instead of via Depends(...) so disabled deployments
    # never load spaCy models or fail when PostgreSQL is unconfigured.
    analyzer = get_pii_analyzer(settings=settings)
    mappings_repo = get_mappings_repository(pool=get_db_pool(request))
    return ConsistentPseudonymizer(
        analyzer=analyzer,
        mapping_store=PostgresMappingStore(mappings_repo),
        salt=resolve_pii_salt(settings),
        faker_locale=settings.pii_faker_locale,
    )
