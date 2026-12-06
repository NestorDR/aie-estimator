-- migrate: no-transaction
-- 0006_chunks_content_fts_gin_index.sql
-- Concurrent GIN expression index on public.chunks.content for English full-text search.
--
-- PostgreSQL's 'english' configuration:
--   1. Stems inflected words to a shared root (e.g., authentication/authenticating -> 'authent',
--      reservations/reservation -> 'reserv') so grammatical variants match across queries and chunks.
--   2. Strips common stop words (e.g., for, with, and, the) so missing glue words do not break matches.
--   3. Lowercases and preserves non-dictionary technical acronyms and hyphenated identifiers
--      (e.g., FHIR, PSD2, OAuth, JWT, SCADA, AUTH-001 -> 'auth-001', 'auth', '001').
--
-- Uses an expression index rather than a STORED generated column so concurrent creation runs as a
-- single non-transactional statement with zero table rewrite and zero extra heap tuple storage.
-- Queries must use the exact to_tsvector('english', c.content) expression for PostgreSQL to pick this index.

CREATE INDEX CONCURRENTLY IF NOT EXISTS ix_chunks_content_fts_gin
    ON public.chunks
    USING gin (to_tsvector('english', content));
