# tests/dependencies/test_ingestion_dependencies.py
"""Unit tests for offline ingestion catalog and PII dependency factories."""

# --- Python Standard Library ---
from collections.abc import Callable
from pathlib import Path
from unittest.mock import MagicMock

# --- Third Party Libraries ---
from fastapi import Request
from psycopg_pool import AsyncConnectionPool

# --- App modules ---
from aie_estimator.dependencies.ingestion_dependencies import (
    get_catalog,
    get_pii_analyzer,
    get_pii_pseudonymizer,
)
from aie_estimator.ingestion.pii.analyzer import PresidioPiiAnalyzer
from aie_estimator.ingestion.pii.pseudonymizer import ConsistentPseudonymizer
from aie_estimator.settings import Environment, Settings


def test_get_catalog_reloads_on_each_call(tmp_path: Path) -> None:
    """
    GIVEN a catalog YAML file updated on disk between get_catalog calls
    WHEN get_catalog is called twice with the same Settings
    THEN the second call reflects the updated file without process restart.

    :param tmp_path: Pytest temporary directory fixture.
    """
    catalog_file = tmp_path / "catalog.yaml"
    catalog_file.write_text('version: "1.0.0"\nsources: []\n', encoding="utf-8")
    settings = Settings(app_env=Environment.TEST, catalog_path=catalog_file)

    first = get_catalog(settings=settings)
    assert first.version == "1.0.0"

    catalog_file.write_text('version: "1.0.1"\nsources: []\n', encoding="utf-8")
    second = get_catalog(settings=settings)
    assert second.version == "1.0.1"


def test_get_pii_dependencies_enabled_and_disabled(
    make_request: Callable[[AsyncConnectionPool | None], Request],
) -> None:
    """
    GIVEN Settings with PII pseudonymization enabled or disabled
    WHEN get_pii_analyzer and get_pii_pseudonymizer are resolved
    THEN enabled returns ConsistentPseudonymizer and disabled returns None without touching db_pool.

    :param make_request: Request factory fixture.
    """
    enabled_settings = Settings(app_env=Environment.TEST, pii_pseudonymization_enabled=True)
    analyzer = get_pii_analyzer(settings=enabled_settings)
    assert isinstance(analyzer, PresidioPiiAnalyzer)

    mock_pool = MagicMock(spec=AsyncConnectionPool)
    pseudonymizer = get_pii_pseudonymizer(
        request=make_request(mock_pool),
        settings=enabled_settings,
    )
    assert isinstance(pseudonymizer, ConsistentPseudonymizer)

    disabled_settings = Settings(app_env=Environment.TEST, pii_pseudonymization_enabled=False)
    assert get_pii_pseudonymizer(request=make_request(None), settings=disabled_settings) is None
