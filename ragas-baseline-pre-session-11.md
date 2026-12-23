# Pre-Session 11 RAGAS Generation Baseline & Citation Audit

Evaluation of the grounded RAG estimation pipeline (`RagEstimator` + `rag_estimation/v2` line-level citations + `verify_citations`) against the live PostgreSQL `pgvector` corpus (`86` documents / `1,622` chunks) and the curated 5-query generation golden set ([`golden_generation_ps11.json`](backend/data/samples/golden_generation_ps11.json)).

## 1. Configuration

- **Generator**: [`RagEstimator.estimate_from_transcript_with_details`](backend/src/aie_estimator/generation/rag/estimator.py) (`mode="hybrid"`, `k=5`, `RAG_ESTIMATION_PROMPT_VERSION=v2`, `reasoner-fast` → `gpt-6-luna`, `document_types=["historical_budget"]`)
- **Retrieval defaults**: `RERANKER_ENABLED=true` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), `TEMPORAL_DECAY_ENABLED=true` (`half_life=900` days), `distance_threshold=0.6`
- **RAGAS scorer (`ragas 0.4.4`)**: Judge `reasoner-fast` (`_ProfileRagasLLM` via `call_llm` + `llm_profiles.yml` → `gpt-6-luna`), embeddings `text-embedding-3-small` (`OpenAIEmbeddings`)
- **Machine-readable output**: [`ragas_baseline_ps11.json`](backend/evals/ragas_baseline_ps11.json)
- **Live citation audit**: [`citation_report_ps11.txt`](backend/evals/citation_report_ps11.txt)
- **Evaluation guide**: [RAG Generation Evaluation (RAGAS)](docs/rag-ragas-evaluation.md)

---

## 2. RAGAS Generation Quality Baseline (`4 Metrics × 5 Queries + Average`)

| Query | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
| :--- | ---: | ---: | ---: | ---: |
| Q1 | 0.7895 | 0.5743 | 0.8667 | 0.5000 |
| Q2 | 0.6429 | 0.1958 | 0.7000 | 0.5000 |
| Q3 | 0.5000 | 0.3113 | 0.8056 | 0.5000 |
| Q4 | 0.7692 | 0.4633 | 0.7000 | 0.6667 |
| Q5 | 0.3750 | 0.1992 | 1.0000 | 0.5000 |
| **Average** | **0.6153** | **0.3488** | **0.8145** | **0.5333** |

---

## 3. Per-Query Citation Audit (`Q1`–`Q5`)

| Query | Confidence | Hours | Contexts | Grounded | Dangling | Insufficient | Verified IDs | Cited Budgets | Dangling IDs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| Q1 | medium | 331h | 5 | 3 | 0 | 0 | 5751, 5785, 5786 | TASK-2024-0059, BUD-2024-001 | none |
| Q2 | medium | 290h | 5 | 3 | 0 | 1 | 5374, 5800, 5801 | TASK-2025-0043, BUD-2024-005 | none |
| Q3 | medium | 224h | 5 | 3 | 0 | 1 | 4501, 5592, 5814 | TASK-2025-0011, TASK-2025-0053, BUD-2024-009 | none |
| Q4 | high | 348h | 5 | 3 | 0 | 0 | 4628, 5826, 5828 | TASK-2024-0016, BUD-2024-013 | none |
| Q5 | medium | 260h | 5 | 2 | 0 | 2 | 5786, 5794 | BUD-2024-001, BUD-2024-003 | none |

---

## 4. Real-Estimate Citation Verification Report

Executed via `uv --directory backend run python scripts/verify_citations_s11.py --output evals/citation_report_ps11.txt` on [`examples/transcripts/01_clear.txt`](examples/transcripts/01_clear.txt) (saved in [`citation_report_ps11.txt`](backend/evals/citation_report_ps11.txt)):

```text
=== Citation Verification ===
confidence=high total_estimated_hours=280
lines: total=2 grounded=2 dangling=0 insufficient=0
verified_citations=[5784, 5785]
dangling_citations=[]

MODULE             TASK                       STATUS        CITED        MISSING
----------------------------------------------------------------------------------
Authentication & Access OAuth 2.0 authentication backend grounded      [5784]       []
PSD2 Open Banking  PSD2 open banking connectors grounded      [5785]       []
```

---

## 5. Diagnostic Note

All five queries achieved zero dangling citations (`0/18` lines dangling; `Q2`, `Q3`, and `Q5` flagged `1`–`2` unsupported tasks as `insufficient` while grounding `2`–`3` tasks against `BUD-*` and `TASK-*` sources) and strong `Context Precision` (`0.8145` average, `0.7000`–`1.0000`). However, average `Context Recall` (`0.5333`), `Faithfulness` (`0.6153`), and `Answer Relevancy` (`0.3488`) show clear room for improvement: `retrieval_max_chunks_per_document=2` and `k=5` still leave 1–2 budget components out of context per query, and `Answer Relevancy` is penalized by structured `Total estimated hours:` / `Module:` / `Assumptions:` formatting.

---

## 6. Practical Guidelines for Writing `ground_truth` and Improving RAGAS Metrics

### Writing Optimal `ground_truth` References (for Reliable `Context Recall`)
- **One verifiable claim per sentence (atomicity)**: Split multi-component breakdowns into short, independent sentences. RAGAS evaluates `Context Recall` sentence-by-sentence (`attributed_sentences / total_sentences`), so a single compound sentence containing one missing component is scored `0` as a whole.
- **Anchor only in retrievable corpus facts**: Avoid computed totals or synthetic assumptions that do not appear in any individual chunk; `Context Recall` grades whether the retriever surfaced the reference facts.
- **Match corpus units and terminology**: Use the same language and units (`hours`, not `engineer-days`) and component names present in the indexed budgets to avoid false negatives by the judge.
- **Exclude internal IDs and conversational filler**: Keep `BUD-*`/`TASK-*` identifiers in separate metadata fields (`relevant_budget_ids`) rather than inside the reference prose.
- **Freeze `ground_truth` after setting the baseline**: Keep reference answers fixed across pipeline experiments so metric changes reflect system improvements rather than test rewording.

### Levers for Improving Each RAGAS Metric
- **Context Recall**: Raise `k` or `retrieval_max_chunks_per_document` (or synthesize across budgets) when relevant components span multiple documents or exceed 2 chunks per budget; write atomic `ground_truth` sentences.
- **Context Precision**: Tighten reranking thresholds, metadata filters, and query routing so top-ranked chunks directly answer the requested scope without noisy partial matches.
- **Faithfulness**: Instruct the generator to state only claims and numbers explicitly present in `<sources>` (avoiding speculative duration or planning assumptions unless grounded) and verify line-level citations.
- **Answer Relevancy**: Keep `render_estimate_text` (or the user-facing summary) focused on direct domain prose that mirrors the question rather than rigid boilerplate labels, which can penalize RAGAS reverse-question generation.
