-- 0007_pg_stat_statements_extension.sql
-- Register pg_stat_statements for query execution latency and call tracking.
-- Requires shared_preload_libraries=pg_stat_statements configured on the PostgreSQL server.

CREATE EXTENSION IF NOT EXISTS pg_stat_statements;
