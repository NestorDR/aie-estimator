-- migrate: no-transaction
-- 0008_documents_document_type_index.sql
-- Concurrent B-tree index on public.documents.document_type for multi-family filtering.

CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_documents_document_type
    ON public.documents (document_type);
