# tests/foundation/persistence/test_migrate.py

# --- Python Standard Library ---
from contextlib import nullcontext
from typing import Any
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
        (
            "0004_chunks_hnsw_halfvec_index.sql",
            (
                "-- migrate: no-transaction",
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunks_embedding_hnsw_halfvec_cosine",
                "USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)",
                "WITH (m = 16, ef_construction = 200)",
            ),
        ),
        (
            "0005_documents_metadata_gin_index.sql",
            (
                "-- migrate: no-transaction",
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_documents_metadata_gin",
                "ON public.documents",
                "USING gin (metadata)",
            ),
        ),
        (
            "0006_chunks_content_fts_gin_index.sql",
            (
                "-- migrate: no-transaction",
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunks_content_fts_gin",
                "ON public.chunks",
                "USING gin (to_tsvector('english', content))",
            ),
        ),
        (
            "0007_pg_stat_statements_extension.sql",
            ("CREATE EXTENSION IF NOT EXISTS pg_stat_statements;",),
        ),
        (
            "0008_documents_document_type_index.sql",
            (
                "-- migrate: no-transaction",
                "CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_documents_document_type",
                "ON public.documents (document_type)",
            ),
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
    conn = _RecordingConnection(applied=[("0001_initial_schema.sql",)])
    scripts = [
        ("0001_initial_schema.sql", "CREATE TABLE IF NOT EXISTS t1 ();"),
        ("0002_next.sql", "CREATE TABLE IF NOT EXISTS t2 ();"),
    ]

    with (
        patch("aie_estimator.foundation.persistence.migrate.list_migration_scripts", return_value=scripts),
        patch("aie_estimator.foundation.persistence.migrate.psycopg.connect", return_value=conn),
    ):
        applied = apply_migrations({"host": "localhost", "port": 5432, "user": "u", "password": "p", "dbname": "db"})

    assert applied == ["0002_next.sql"]
    executed_sqls = [sql for sql, _ in conn.executed]
    assert "CREATE TABLE IF NOT EXISTS t2 ();" in executed_sqls
    assert "CREATE TABLE IF NOT EXISTS t1 ();" not in executed_sqls
    assert conn.tx_count == 2


def test_apply_migrations_propagates_sql_error() -> None:
    """
    GIVEN a migration script execution that raises a database error
    WHEN apply_migrations is invoked
    THEN the exception is logged and re-raised.
    """
    conn = _RecordingConnection(applied=[], fail_on_sql="BAD SQL;", error_message="SQL syntax error")

    with (
        patch(
            "aie_estimator.foundation.persistence.migrate.list_migration_scripts",
            return_value=[("0001_initial_schema.sql", "BAD SQL;")],
        ),
        patch("aie_estimator.foundation.persistence.migrate.psycopg.connect", return_value=conn),
        pytest.raises(RuntimeError, match=r"SQL syntax error"),
    ):
        apply_migrations({"host": "localhost", "port": 5432, "user": "u", "password": "p", "dbname": "db"})

    assert not any("INSERT INTO public.schema_migrations" in sql for sql, _ in conn.executed)


class _RecordingConnection:
    """Minimal connection stub tracking autocommit transitions, transaction blocks, and executed SQL."""

    def __init__(
        self,
        *,
        applied: list[tuple[str]],
        fail_on_sql: str | None = None,
        error_message: str = "CONCURRENTLY failed",
    ) -> None:
        self._applied = applied
        self._fail_on_sql = fail_on_sql
        self._error_message = error_message
        self._autocommit = False
        self.autocommit_history: list[bool] = []
        self.executed: list[tuple[str, Any]] = []
        self.tx_count = 0

    @property
    def autocommit(self) -> bool:
        return self._autocommit

    @autocommit.setter
    def autocommit(self, value: bool) -> None:
        self._autocommit = value
        self.autocommit_history.append(value)

    def transaction(self) -> nullcontext[None]:
        self.tx_count += 1
        return nullcontext()

    def execute(self, sql: str, params: Any = None) -> MagicMock:
        self.executed.append((sql, params))
        if self._fail_on_sql is not None and self._fail_on_sql in sql:
            raise RuntimeError(self._error_message)
        result = MagicMock()
        if "SELECT version FROM public.schema_migrations" in sql:
            result.fetchall.return_value = self._applied
        return result

    def __enter__(self) -> _RecordingConnection:
        return self

    def __exit__(self, *_args: Any) -> bool:
        return False


def test_apply_migrations_runs_no_transaction_directive_in_autocommit_and_restores_transactional_mode() -> None:
    """
    GIVEN a pending script with -- migrate: no-transaction followed by a standard script
    WHEN apply_migrations is invoked
    THEN the no-transaction script executes with autocommit=True before version recording and restores autocommit=False.
    """
    conn = _RecordingConnection(applied=[])
    scripts = [
        ("0004_index.sql", "-- migrate: no-transaction\nCREATE INDEX CONCURRENTLY IF NOT EXISTS ix ON t (c);"),
        ("0005_after.sql", "CREATE TABLE IF NOT EXISTS t2 ();"),
    ]

    with (
        patch("aie_estimator.foundation.persistence.migrate.list_migration_scripts", return_value=scripts),
        patch("aie_estimator.foundation.persistence.migrate.psycopg.connect", return_value=conn),
    ):
        applied = apply_migrations({"host": "localhost", "port": 5432, "user": "u", "password": "p", "dbname": "db"})

    assert applied == ["0004_index.sql", "0005_after.sql"]
    assert conn.autocommit_history == [True, False]
    assert conn.autocommit is False
    # 1 transaction for schema_migrations setup + 1 transaction for 0005_after.sql (none for 0004_index.sql).
    assert conn.tx_count == 2
    assert ("INSERT INTO public.schema_migrations (version) VALUES (%s);", ("0004_index.sql",)) in conn.executed
    assert ("INSERT INTO public.schema_migrations (version) VALUES (%s);", ("0005_after.sql",)) in conn.executed


def test_apply_migrations_no_transaction_failure_restores_autocommit_without_recording_version() -> None:
    """
    GIVEN a -- migrate: no-transaction script whose DDL raises a PostgreSQL error
    WHEN apply_migrations is invoked
    THEN autocommit is restored to False, the version is not inserted, and the error propagates.
    """
    conn = _RecordingConnection(applied=[], fail_on_sql="CREATE INDEX CONCURRENTLY")
    scripts = [("0004_index.sql", "  -- MIGRATE: NO-TRANSACTION  \nCREATE INDEX CONCURRENTLY ix ON t (c);")]

    with (
        patch("aie_estimator.foundation.persistence.migrate.list_migration_scripts", return_value=scripts),
        patch("aie_estimator.foundation.persistence.migrate.psycopg.connect", return_value=conn),
        pytest.raises(RuntimeError, match=r"CONCURRENTLY failed"),
    ):
        apply_migrations({"host": "localhost", "port": 5432, "user": "u", "password": "p", "dbname": "db"})

    assert conn.autocommit_history == [True, False]
    assert conn.autocommit is False
    assert conn.tx_count == 1
    assert not any("INSERT INTO public.schema_migrations" in sql for sql, _ in conn.executed)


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
