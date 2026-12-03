-- 0003_pgvector_documents_and_chunks.sql
-- Session 8 Topic 1: Activate pgvector extension and create documents + chunks schema without vector indexes

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.documents
(
    id            bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_path   text        NOT NULL,
    document_type text        NOT NULL,
    ingested_at   timestamptz NOT NULL DEFAULT now(),
    metadata      jsonb       NOT NULL DEFAULT '{}'::jsonb
);

COMMENT ON TABLE public.documents IS 'Ingested source documents owning provenance and document-level metadata for RAG chunks';
COMMENT ON COLUMN public.documents.id IS 'Internal surrogate identifier';
COMMENT ON COLUMN public.documents.source_path IS 'Canonical unique source identifier used for duplicate-ingestion conflict detection';
COMMENT ON COLUMN public.documents.document_type IS 'Document category (e.g., historical_budget, transcript)';
COMMENT ON COLUMN public.documents.ingested_at IS 'Timestamp when the document was ingested';
COMMENT ON COLUMN public.documents.metadata IS 'Flexible JSONB document-level metadata';

-- Enforce source_path uniqueness in PostgreSQL to prevent concurrent-ingest race conditions (HTTP 409) without a duplicate B-tree index.
CREATE UNIQUE INDEX IF NOT EXISTS ix_documents_source_path
    ON public.documents (source_path);

CREATE TABLE IF NOT EXISTS public.chunks
(
    id          bigint      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint      NOT NULL REFERENCES public.documents (id) ON DELETE CASCADE,
    chunk_type  text        NOT NULL,
    content     text        NOT NULL,
    embedding   vector(1536),
    metadata    jsonb       NOT NULL DEFAULT '{}'::jsonb,
    created_at  timestamptz NOT NULL DEFAULT now()
);

COMMENT ON TABLE public.chunks IS 'Embedded text chunks belonging to ingested documents for semantic search';
COMMENT ON COLUMN public.chunks.id IS 'Internal surrogate identifier';
COMMENT ON COLUMN public.chunks.document_id IS 'Owning document identifier (cascades deletes from public.documents)';
COMMENT ON COLUMN public.chunks.chunk_type IS 'Chunk category derived from chunking strategy (e.g., budget_component, transcript_topic)';
COMMENT ON COLUMN public.chunks.content IS 'Normalized chunk text payload used for embedding and retrieval';
COMMENT ON COLUMN public.chunks.embedding IS '1536-dimensional text-embedding-3-small vector (nullable for deferred embedding workflows)';
COMMENT ON COLUMN public.chunks.metadata IS 'Flexible JSONB chunk metadata indexed via GIN for arbitrary attribute lookups';
COMMENT ON COLUMN public.chunks.created_at IS 'Timestamp when the chunk row was persisted';

CREATE INDEX IF NOT EXISTS ix_chunks_document_id
    ON public.chunks (document_id);

CREATE INDEX IF NOT EXISTS ix_chunks_chunk_type
    ON public.chunks (chunk_type);

CREATE INDEX IF NOT EXISTS ix_chunks_metadata_gin
    ON public.chunks USING gin (metadata);
