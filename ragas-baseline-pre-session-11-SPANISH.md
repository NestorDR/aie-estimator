# Baseline RAGAS de Generación y Auditoría de Citas (Pre-Sesión 11)

Evaluación del pipeline de estimación RAG con citas verificables (`RagEstimator` + plantilla `rag_estimation/v2` a nivel de línea + `verify_citations`) sobre el corpus vivo en PostgreSQL + `pgvector` (`86` documentos / `1.622` chunks) y el conjunto dorado de 5 consultas ([`golden_generation_ps11.json`](backend/data/samples/golden_generation_ps11.json)).

## 1. Configuración

- **Generador**: [`RagEstimator.estimate_from_transcript_with_details`](backend/src/aie_estimator/generation/rag/estimator.py) (`mode="hybrid"`, `k=5`, `RAG_ESTIMATION_PROMPT_VERSION=v2`, `reasoner-fast` → `gpt-6-luna`, `document_types=["historical_budget"]`)
- **Recuperación por defecto**: `RERANKER_ENABLED=true` (`cross-encoder/ms-marco-MiniLM-L-6-v2`), `TEMPORAL_DECAY_ENABLED=true` (`half_life=900` días), `distance_threshold=0.6`
- **Evaluador RAGAS (`ragas 0.4.4`)**: Juez `reasoner-fast` (`_ProfileRagasLLM` vía `call_llm` + `llm_profiles.yml` → `gpt-6-luna`), embeddings `text-embedding-3-small` (`OpenAIEmbeddings`)
- **Salida JSON**: [`ragas_baseline_ps11.json`](backend/evals/ragas_baseline_ps11.json)
- **Reporte de citas en vivo**: [`citation_report_ps11.txt`](backend/evals/citation_report_ps11.txt)
- **Guía de evaluación**: [RAG Generation Evaluation (RAGAS)](docs/rag-ragas-evaluation.md)

---

## 2. Tabla Baseline de Calidad RAGAS (`4 Métricas × 5 Consultas + Promedio`)

| Query | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
| :--- | ---: | ---: | ---: | ---: |
| Q1 | 0.7895 | 0.5743 | 0.8667 | 0.5000 |
| Q2 | 0.6429 | 0.1958 | 0.7000 | 0.5000 |
| Q3 | 0.5000 | 0.3113 | 0.8056 | 0.5000 |
| Q4 | 0.7692 | 0.4633 | 0.7000 | 0.6667 |
| Q5 | 0.3750 | 0.1992 | 1.0000 | 0.5000 |
| **Average** | **0.6153** | **0.3488** | **0.8145** | **0.5333** |

---

## 3. Resumen de Citas por Consulta (`Q1`–`Q5`)

| Query | Confidence | Hours | Contexts | Grounded | Dangling | Insufficient | Verified IDs | Cited Budgets | Dangling IDs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| Q1 | medium | 331h | 5 | 3 | 0 | 0 | 5751, 5785, 5786 | TASK-2024-0059, BUD-2024-001 | none |
| Q2 | medium | 290h | 5 | 3 | 0 | 1 | 5374, 5800, 5801 | TASK-2025-0043, BUD-2024-005 | none |
| Q3 | medium | 224h | 5 | 3 | 0 | 1 | 4501, 5592, 5814 | TASK-2025-0011, TASK-2025-0053, BUD-2024-009 | none |
| Q4 | high | 348h | 5 | 3 | 0 | 0 | 4628, 5826, 5828 | TASK-2024-0016, BUD-2024-013 | none |
| Q5 | medium | 260h | 5 | 2 | 0 | 2 | 5786, 5794 | BUD-2024-001, BUD-2024-003 | none |

---

## 4. Reporte de Verificación de Citas sobre Estimación Real

Ejecutado con `uv --directory backend run python scripts/verify_citations_s11.py --output evals/citation_report_ps11.txt` sobre [`examples/transcripts/01_clear.txt`](examples/transcripts/01_clear.txt) (guardado en [`citation_report_ps11.txt`](backend/evals/citation_report_ps11.txt)):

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

## 5. Nota Diagnóstica

Las cinco consultas lograron cero citas colgantes (`0/18` líneas *dangling*; `Q2`, `Q3` y `Q5` marcaron `1`–`2` tareas sin respaldo como `insufficient` mientras fundamentaron `2`–`3` tareas contra presupuestos `BUD-*` y `TASK-*`) y una `Context Precision` alta (`0.8145` de promedio, `0.7000`–`1.0000`). Aun así, `Context Recall` (`0.5333`), `Faithfulness` (`0.6153`) y `Answer Relevancy` (`0.3488`) mantienen margen claro de mejora: `retrieval_max_chunks_per_document=2` y `k=5` siguen dejando 1–2 componentes del presupuesto fuera del contexto por consulta, y `Answer Relevancy` queda penalizada por el formato estructurado con cabeceras (`Total estimated hours:`, `Module:`, `Assumptions:`).

---

## 6. Reglas Prácticas para Redactar `ground_truth` y Mejorar las Métricas RAGAS

### Reglas para Redactar `ground_truth` Óptimos (y Medir Bien `Context Recall`)
- **Una afirmación verificable por oración (atomicidad)**: separa los distintos componentes en oraciones cortas e independientes. RAGAS evalúa `Context Recall` frase por frase (`oraciones_atribuidas / total_oraciones`), por lo que una sola frase compuesta con un dato ausente se marca como `0` por completo.
- **Basado solo en hechos recuperables del corpus**: evita totales calculados o supuestos que no figuren literalmente en algún chunk individual; `Context Recall` mide si el *retriever* recuperó los hechos de referencia.
- **Mismas unidades y terminología que el corpus**: usa el mismo idioma y unidades (`hours`, no `engineer-days`) y nombres de componentes consistentes con los documentos indexados para evitar falsos negativos del juez.
- **Sin identificadores internos ni relleno**: mantén los códigos `BUD-*`/`TASK-*` en campos separados (`relevant_budget_ids`), fuera de la prosa de referencia.
- **Congelar el `ground_truth` tras fijar el baseline**: no cambies las respuestas de referencia entre experimentos para que las variaciones en las métricas reflejen cambios reales del sistema y no de redacción.

### Palancas para Mejorar Cada Métrica RAGAS
- **Context Recall**: aumentar `k` o `retrieval_max_chunks_per_document` (o sintetizar varios presupuestos) cuando los componentes requeridos superen 2 chunks por documento o se repartan entre varios presupuestos; redactar `ground_truth` con frases atómicas.
- **Context Precision**: ajustar el *reranking*, los filtros de metadatos y el enrutado de consultas para que los primeros chunks respondan directamente al alcance pedido sin coincidencias parciales ruidosas.
- **Faithfulness**: instruir al generador para emitir únicamente cifras y afirmaciones presentes de forma explícita en `<sources>` (evitando suposiciones no respaldadas sobre plazos o equipo) y verificar las citas a nivel de línea.
- **Answer Relevancy**: mantener `render_estimate_text` (o el resumen devuelto al usuario) en prosa directa alineada con la pregunta en lugar de etiquetas rígidas, que suelen penalizar la generación inversa de preguntas de RAGAS.
