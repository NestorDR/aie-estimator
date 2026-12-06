-- migrate: no-transaction
-- 0005_documents_metadata_gin_index.sql
-- Concurrent GIN index on public.documents.metadata for JSONB containment (@>) filtering.
-- GIN: Generalized Inverted Index

CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_documents_metadata_gin
    ON public.documents
    USING gin (metadata);
