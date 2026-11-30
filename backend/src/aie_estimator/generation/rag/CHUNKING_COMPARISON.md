# Chunking Strategy Comparison

- **Embedding model**: `text-embedding-3-small` (`$0.02 / 1M` input tokens)
- **Corpora**: [`budgets_sample.json`](../../../../data/samples/budgets_sample.json) (17 budgets, 60 components) and [`transcript_sample.txt`](../../../../data/samples/transcript_sample.txt) (16 turns)
- **Tool**: [`compare_chunkers.py`](../../../../scripts/compare_chunkers.py) via [`ChunkingComparator`](analysis/comparison.py)
- **Run date**: 2026-11-30

**Contents**:
1. [Budget Corpus Health](#budget-corpus-health)
2. [Top-k Retrieval Signals](#top-k-retrieval-signals)
3. [Budget Conclusions](#budget-conclusions--session-8-guidance)
4. [Transcript Topic Segmentation](#transcript-topic-segmentation)
5. [Transcript Segmentation Conclusions](#transcript-segmentation-conclusions)

**How to read this report**:
- `Min`, `P50`, `P95`, and `Max` are **BPE token counts** (`tiktoken`) per chunk.
- `Orphans (<20)` and `Obese (>800)` count chunks outside the healthy `[20, 800]` token range.
- `Extra Calls` counts auxiliary LLM or embedding calls made during chunking itself (`0` for deterministic strategies).
- `Total USD` is the **end-to-end ingestion cost** (`extra_cost_usd + embedding_cost_usd`), capturing both chunking overhead and the cost of embedding all resulting chunks.

## Budget Corpus Health

| Strategy | Chunks | Min | P50 | P95 | Max | Orphans (<20) | Obese (>800) | Extra Calls | Total USD | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `structural` | 60 | 57 | 78.0 | 96.0 | 1391 | 0 | 1 | 0 | 0.000119 | 107.6 |
| `recursive` | 23 | 10 | 189.0 | 457.0 | 493 | 1 | 0 | 0 | 0.000097 | 5.5 |
| `hierarchical` | 77 | 57 | 81.0 | 236.0 | 1472 | 0 | 2 | 0 | 0.000214 | 3.0 |
| `semantic` | 36 | 14 | 86.0 | 178.0 | 876 | 2 | 1 | 17 | 0.000177 | 7558.6 |
| `propositional` | 659 | 6 | 12.0 | 19.0 | 1391 | 639 | 1 | 60 | 0.012175 | 28140.9 |
| `contextual_retrieval` | 60 | 106 | 145.0 | 183.0 | 1468 | 0 | 1 | 60 | 0.019397 | 43645.6 |

## Top-k Retrieval Signals

### OAuth 2.0 authentication backend with JWT tokens for fintech mobile app

- **structural**: `BUD-2024-001::AUTH-001` (0.6441), `BUD-2024-001::PSD2-002` (0.5339), `BUD-2024-001::NOTIF-004` (0.5122)
- **recursive**: `BUD-2024-001::r0` (0.5097), `BUD-2024-003::r0` (0.3718), `BUD-2024-004::r0` (0.3516)
- **hierarchical**: `BUD-2024-001::AUTH-001` (0.6442), `BUD-2024-001::PSD2-002` (0.5338), `BUD-2024-001::NOTIF-004` (0.5122)
- **semantic**: `BUD-2024-001::sem0` (0.6283), `BUD-2024-003::sem0` (0.4426), `BUD-2024-001::sem1` (0.4330)
- **propositional**: `BUD-2024-001::AUTH-001::prop0` (0.7107), `BUD-2024-001::AUTH-001::prop11` (0.6261), `BUD-2024-001::AUTH-001::prop6` (0.6256)
- **contextual_retrieval**: `BUD-2024-001::AUTH-001` (0.6256), `BUD-2024-001::PSD2-002` (0.4832), `BUD-2024-001::NOTIF-004` (0.4655)

### E-commerce product catalog search, inventory sync, and checkout workflow

- **structural**: `BUD-2024-005::CATALOG-001` (0.5724), `BUD-2024-005::CART-002` (0.5540), `BUD-2024-008::RESALE-003` (0.5259)
- **recursive**: `BUD-2024-005::r0` (0.5269), `BUD-2024-008::r0` (0.4930), `BUD-2024-017::r0` (0.4886)
- **hierarchical**: `BUD-2024-005::CATALOG-001` (0.5724), `BUD-2024-005::CART-002` (0.5539), `BUD-2024-005::parent` (0.5269)
- **semantic**: `BUD-2024-005::sem0` (0.5586), `BUD-2024-007::sem1` (0.5562), `BUD-2024-017::sem1` (0.5435)
- **propositional**: `BUD-2024-005::CART-002::prop0` (0.5618), `BUD-2024-005::CATALOG-001::prop8` (0.5514), `BUD-2024-007::INV-003::prop0` (0.5449)
- **contextual_retrieval**: `BUD-2024-005::CATALOG-001` (0.5547), `BUD-2024-005::CART-002` (0.5196), `BUD-2024-008::RESALE-003` (0.5104)

### GDPR data privacy compliance, audit logging, and PII pseudonymization

- **structural**: `BUD-2024-012::ANON-002` (0.4637), `BUD-2024-009::CONSENT-004` (0.4246), `BUD-2024-012::EXPORT-003` (0.4003)
- **recursive**: `BUD-2024-012::r0` (0.4408), `BUD-2024-001::r0` (0.3103), `BUD-2024-009::r0` (0.2903)
- **hierarchical**: `BUD-2024-012::ANON-002` (0.4637), `BUD-2024-012::parent` (0.4408), `BUD-2024-009::CONSENT-004` (0.4248)
- **semantic**: `BUD-2024-009::sem1` (0.5370), `BUD-2024-012::sem1` (0.4983), `BUD-2024-012::sem0` (0.3893)
- **propositional**: `BUD-2024-009::CONSENT-004::prop2` (0.5302), `BUD-2024-012::ANON-002::prop0` (0.4606), `BUD-2024-012::ANON-002::prop7` (0.4532)
- **contextual_retrieval**: `BUD-2024-012::ANON-002` (0.4318), `BUD-2024-009::CONSENT-004` (0.4185), `BUD-2024-012::EXPORT-003` (0.3941)

### Autenticacion OAuth y cumplimiento PSD2 para banca movil

- **structural**: `BUD-2024-001::PSD2-002` (0.5839), `BUD-2024-001::AUTH-001` (0.5495), `BUD-2024-001::NOTIF-004` (0.4818)
- **recursive**: `BUD-2024-001::r0` (0.4520), `BUD-2024-016::r1` (0.2994), `BUD-2024-016::r4` (0.2986)
- **hierarchical**: `BUD-2024-001::PSD2-002` (0.5838), `BUD-2024-001::AUTH-001` (0.5495), `BUD-2024-001::NOTIF-004` (0.4818)
- **semantic**: `BUD-2024-001::sem0` (0.5295), `BUD-2024-001::sem1` (0.4438), `BUD-2024-002::sem1` (0.3431)
- **propositional**: `BUD-2024-001::TXN-003::prop1` (0.7020), `BUD-2024-001::NOTIF-004::prop1` (0.6843), `BUD-2024-001::PSD2-002::prop0` (0.6387)
- **contextual_retrieval**: `BUD-2024-001::PSD2-002` (0.4993), `BUD-2024-001::AUTH-001` (0.4810), `BUD-2024-001::NOTIF-004` (0.3957)

## Budget Conclusions & Session 8 Guidance

- **Default budget strategy (`structural` / `hierarchical`)**: `structural` (`60` chunks, `0` orphans, `P50 = 78.0`, `$0.000119`, `107.6 ms`) and `hierarchical` (`77` chunks, `0` orphans, `$0.000214`, `3.0 ms`) deliver the strongest precision-to-cost balance across both English and Spanish queries (`0.6441` on OAuth, `0.5724` on E-commerce, `0.5839` on Spanish PSD2/OAuth). `hierarchical` is preferable when Session 8 retrieval needs parent-level full-budget context (`::parent`) alongside component-level matches.
- **Why `contextual_retrieval` did not improve scores here**: [`render_component_text()`](chunking/helpers.py) already prepends `[Project: ...]` and `[Client sector: ... | Year: ... | Main tech: ...]` headers to each component. Adding an LLM summary increased cost ~160x (`$0.019397` vs. `$0.000119`) and latency (`43.6 s`) while slightly diluting cosine similarity (`0.6256` vs. `0.6441` on OAuth).
- **Why `propositional` needs coalescing before production**: Atomic decomposition produced `659` chunks with `639` orphans (`< 20` tokens, `P50 = 12.0`, `$0.012175`, `28.1 s`). Although individual propositions scored high on keyword-aligned queries (`0.7107`), tiny fragments lose surrounding effort/complexity context.
- **Mechanical and semantic baselines**: `recursive` (`23` chunks, `0` obese, `$0.000097`) avoids obese chunks by capping at `512` tokens, but merges unrelated components and trails `structural` on top-1 similarity (`0.5097` vs. `0.6441`). `semantic` (`36` chunks, `2` orphans, `$0.000177`, `7.56 s`) performs well on cross-component themes (`0.5370` on GDPR) at moderate embedding overhead.

## Transcript Topic Segmentation

| Threshold | Chunks | Min | P50 | P95 | Max | Orphans (<20) | Obese (>800) | API Calls | Cost USD | Latency (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0.45 | 6 | 64 | 84.0 | 93.0 | 95 | 0 | 0 | 1 | 0.000006 | 247.1 |
| 0.55 | 6 | 64 | 84.0 | 93.0 | 95 | 0 | 0 | 1 | 0.000006 | 248.4 |
| 0.65 | 6 | 64 | 84.0 | 93.0 | 95 | 0 | 0 | 1 | 0.000006 | 262.6 |

## Transcript Segmentation Conclusions

- `TopicSegmentationChunker` produces `6` balanced topic blocks (`64`–`95` tokens, `0` orphans, `0` obese, `1` batched embedding call = `$0.000006`) across `0.45`, `0.55`, and `0.65` because `min_chunk_tokens = 50` prevents premature splits on short greeting/transition turns, confirming `Settings.transcript_similarity_threshold = 0.55` is stable on [`transcript_sample.txt`](../../../../data/samples/transcript_sample.txt).
