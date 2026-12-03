# tests/foundation/persistence/test_migrate.py

# --- Python Standard Library ---
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

# --- Third Party Libraries ---
from pydantic import SecretStr
import pytest

# --- App modules ---
from aie_estimator.foundation.persistence.migrate import apply_migrations, list_migration_scripts, main
from aie_estimator.settings import Environment, Settings


@pytest.mark.parametrize(
    ("filename", "expected_tokens"),
    [
        ("0001_initial_schema.sql", ("ingestion_jobs", "pseudonym_mappings", "source_names")),
        ("0002_quarantine_and_validation_report.sql", ("validation_report", "quarantined_records", "uq_quarantined_source_key_hash")),
        (
            "0003_pgvector_documents_and_chunks.sql",
            ("CREATE EXTENSION IF NOT EXISTS vector", "public.documents", "public.chunks", "ix_documents_source_path", "ix_chunks_metadata_gin"),
        ),
    ],
)
def test_list_migration_scripts_includes_ordered_pure_sql_scripts(
    filename: str,
    expected_tokens: tuple[str, ...],
) -> None:
    """
    GIVEN packaged SQL scripts under persistence/migrations
    WHEN list_migration_scripts is called
    THEN scripts are ordered lexicographically, free of psql \\connect commands, and contain expected schema objects.

    :param filename: Expected migration filename.
    :param expected_tokens: Required SQL tokens expected in the script.
    """
    scripts = list_migration_scripts()
    versions = [version for version, _ in scripts]
    assert versions == sorted(versions)
    assert filename in versions

    sql = dict(scripts)[filename]
    assert "\\connect" not in sql
    for token in expected_tokens:
        assert token in sql


def test_apply_migrations_executes_only_pending_versions() -> None:
    """
    GIVEN two migration scripts where the first is already recorded in schema_migrations
    WHEN apply_migrations is invoked
    THEN only the pending script is executed and recorded.
    """
    mock_conn = MagicMock()
    mock_conn.transaction.side_effect = lambda: nullcontext()
    mock_conn.execute.return_value.fetchall.return_value = [("0001_initial_schema.sql",)]

    mock_connect_cm = MagicMock()
    mock_connect_cm.__enter__.return_value = mock_conn
    mock_connect_cm.__exit__.return_value = False

    scripts = [
        ("0001_initial_schema.sql", "CREATE TABLE IF NOT EXISTS t1 ();"),
        ("0002_next.sql", "CREATE TABLE IF NOT EXISTS t2 ();"),
    ]

    with (
        patch("aie_estimator.foundation.persistence.migrate.list_migration_scripts", return_value=scripts),
        patch("aie_estimator.foundation.persistence.migrate.psycopg.connect", return_value=mock_connect_cm),
    ):
        applied = apply_migrations({"host": "localhost", "port": 5432, "user": "u", "password": "p", "dbname": "db"})

    assert applied == ["0002_next.sql"]
    executed_sqls = [call.args[0] for call in mock_conn.execute.call_args_list]
    assert "CREATE TABLE IF NOT EXISTS t2 ();" in executed_sqls
    assert "CREATE TABLE IF NOT EXISTS t1 ();" not in executed_sqls


def test_apply_migrations_propagates_sql_error() -> None:
    """
    GIVEN a migration script execution that raises a database error
    WHEN apply_migrations is invoked
    THEN the exception is logged and re-raised.
    """
    mock_conn = MagicMock()
    mock_conn.transaction.side_effect = lambda: nullcontext()
    mock_conn.execute.side_effect = [MagicMock(), MagicMock(fetchall=lambda: []), RuntimeError("SQL syntax error")]

    mock_connect_cm = MagicMock()
    mock_connect_cm.__enter__.return_value = mock_conn
    mock_connect_cm.__exit__.return_value = False

    with (
        patch(
            "aie_estimator.foundation.persistence.migrate.list_migration_scripts",
            return_value=[("0001_initial_schema.sql", "BAD SQL;")],
        ),
        patch("aie_estimator.foundation.persistence.migrate.psycopg.connect", return_value=mock_connect_cm),
        pytest.raises(RuntimeError, match=r"SQL syntax error"),
    ):
        apply_migrations({"host": "localhost", "port": 5432, "user": "u", "password": "p", "dbname": "db"})


def test_migrate_main_raises_when_persistence_unconfigured() -> None:
    """
    GIVEN Settings with postgres_password set to None
    WHEN migrate.main is invoked
    THEN a ConnectionError is raised.
    """
    settings = Settings(app_env=Environment.TEST, postgres_password=None)
    with (
        patch("aie_estimator.foundation.persistence.migrate.get_settings", return_value=settings),
        patch("aie_estimator.foundation.persistence.migrate.configure_logging"),
        pytest.raises(ConnectionError, match=r"not configured"),
    ):
        main()


def test_migrate_main_invokes_apply_migrations() -> None:
    """
    GIVEN Settings with discrete PostgreSQL credentials
    WHEN migrate.main is invoked
    THEN apply_migrations is called with the connection kwargs dictionary.
    """
    settings = Settings(
        app_env=Environment.TEST,
        postgres_host="localhost",
        postgres_port=5432,
        postgres_user="estimator",
        postgres_password=SecretStr("secret"),
        postgres_db="estimator",
    )
    with (
        patch("aie_estimator.foundation.persistence.migrate.get_settings", return_value=settings),
        patch("aie_estimator.foundation.persistence.migrate.configure_logging"),
        patch("aie_estimator.foundation.persistence.migrate.apply_migrations", return_value=[]) as mock_apply,
    ):
        main()

    mock_apply.assert_called_once_with(
        {
            "host": "localhost",
            "port": 5432,
            "user": "estimator",
            "password": "secret",
            "dbname": "estimator",
        }
    )
