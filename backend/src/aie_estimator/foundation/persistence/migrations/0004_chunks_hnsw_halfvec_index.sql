-- migrate: no-transaction
-- 0004_chunks_hnsw_halfvec_index.sql
-- Concurrent full HNSW halfvec(1536) cosine expression index on public.chunks.
-- HNSW: Hierarchical Navigable Small World graph
-- Casts embedding::halfvec(1536) at index time to halve graph memory while keeping vector(1536) column precision.
-- Omits WHERE embedding IS NOT NULL because pgvector HNSW already skips NULLs and full indexes match all query shapes.

CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunks_embedding_hnsw_halfvec_cosine
    ON public.chunks
    USING hnsw ((embedding::halfvec(1536)) halfvec_cosine_ops)
    WITH (m = 16, ef_construction = 200);
