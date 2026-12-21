# Comparativa del Pipeline de Recuperación en Sesión 10 (`s10.4`–`s10.6` frente a Línea Base `s10.0`)

## 1. Configuración del Benchmark y Reproducibilidad

- **Corpus**: `86` documentos (`1,622` fragmentos) en PostgreSQL `pgvector/pgvector:pg17`:
  - `17` presupuestos históricos (`60` fragmentos, `2023–2024`) de [`budgets_sample.json`](backend/data/samples/budgets_sample.json)
  - `60` presupuestos históricos (`1,543` fragmentos, `2022–2025`) de [`task_corpus.json`](backend/data/samples/task_corpus.json)
  - `5` transcripciones de reuniones (`11` fragmentos, `2019–2024`) de [`transcripts_sample.json`](backend/data/samples/transcripts_sample.json)
  - `4` documentos técnicos (`8` fragmentos, sin fecha) de [`technical_docs_sample.json`](backend/data/samples/technical_docs_sample.json)
- **Golden Set**: `5` consultas en inglés en [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json) que etiquetan todos los presupuestos coincidentes con `year >= 2024` (`2024–2025`) en el corpus de `77` presupuestos (`17` `BUD-2024-*` + `60` `TASK-2022..2025-*`) para evaluar directamente el decaimiento temporal (`D1` frente a `D0`). El golden set original de `17` presupuestos previo a la Sesión 10 usado en [`retrieval-comparison-pre-session-10-SPANISH.md`](retrieval-comparison-pre-session-10-SPANISH.md) se conserva en [`golden_retrieval_ps10.json`](backend/data/samples/golden_retrieval_ps10.json).
- **Modelo de Embeddings**: `text-embedding-3-small` (`1536` dimensiones).
- **Modelo de Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (inferencia local en CPU).
- **Modelo de Transformación de Consulta**: `reasoner-fast` (usado solo en `D2` con `transform=True`).
- **Carga en Frío del Reranker**: `7017.25 ms` (medida una vez mediante `reranker.score("warmup query", ["warmup document"])` antes de las ejecuciones cronometradas).
- **Protocolo de Ejecución**: `k = 5`, `mode = "hybrid"`, `rerank = True`, `filters = SearchFilters(document_types=["historical_budget"], client_sectors=[sector])` (acotando `filtered_candidates` en SQL por consulta a `176–255` fragmentos del sector frente a los `1,603` totales).
  - **D0** (`temporal_decay=False`, `transform=False`) y **D1** (`temporal_decay=True`, `transform=False`): `1` ejecución de calentamiento descartada + `3` ejecuciones medidas en caliente por consulta (`15` muestras por configuración).
  - **D2** (`temporal_decay=True`, `transform=True`): `1` ejecución medida por consulta (`QueryTransformer.transform` -> `SemanticRetriever.search_by_queries` con `rerank_query=query`).
- **Valores por Defecto de Recuperación**: `distance_threshold = 0.6`, `max_chunks_per_document = 2`, `recall_top_k = 50`, `rrf_k = 60`, `hnsw.ef_search = 40`, `temporal_decay_half_life_days = 900`.
- **Comprobación de Truncado por Umbral**: `0` consultas devolvieron menos de `5` fragmentos bajo `distance_threshold = 0.6` (`Consultas < 5: ninguna`).

## 2. Golden Set Artesanal de 5 Consultas (Referencia `year >= 2024`)

| ID | Sector | Consulta (texto original evaluado) | Etiquetas `budget_id` Relevantes (`year >= 2024`) |
| :--- | :--- | :--- | :--- |
| `Q1` | finance | Mobile banking application with OAuth 2.0 authentication, PSD2 open banking compliance, and a transaction ledger. | `BUD-2024-001`, `TASK-2024-0003`, `TASK-2024-0038`, `TASK-2024-0059` |
| `Q2` | ecommerce | Headless e-commerce storefront with a product catalog, shopping cart checkout, and personalized product recommendations. | `BUD-2024-005`, `BUD-2024-007`, `BUD-2024-017`, `TASK-2024-0009`, `TASK-2024-0012`, `TASK-2025-0017`, `TASK-2025-0025`, `TASK-2025-0043`, `TASK-2024-0060` |
| `Q3` | healthcare | Telemedicine platform for patient appointment scheduling and video consultations with HL7 FHIR integration and clinical records. | `BUD-2024-009`, `BUD-2024-010`, `TASK-2025-0011`, `TASK-2024-0028`, `TASK-2025-0053` |
| `Q4` | industrial | Industrial IoT platform ingesting sensor telemetry for predictive maintenance and SCADA equipment monitoring in a factory. | `BUD-2024-013`, `BUD-2024-015`, `TASK-2024-0016`, `TASK-2024-0023`, `TASK-2025-0042` |
| `Q5` | finance | Real-time payments gateway with fraud detection, settlement reconciliation, and a transaction ledger. | `BUD-2024-001`, `TASK-2024-0003`, `TASK-2024-0038`, `TASK-2025-0041`, `TASK-2024-0054`, `TASK-2024-0059` |

> **Nota sobre Alcance de Etiquetas**: El golden set original de `17` presupuestos previo a la Sesión 10 se conserva en [`golden_retrieval_ps10.json`](backend/data/samples/golden_retrieval_ps10.json). [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json) amplía la cobertura a todos los presupuestos coincidentes con `year >= 2024` (`2024–2025`) en el corpus de `77` presupuestos, tratando los presupuestos antiguos `2022–2023` (`TASK-2022-*`, `TASK-2023-*`) como no objetivo para medir directamente la eficacia del decaimiento temporal (`D1` frente a `D0`). Dado que `k = 5` limita los documentos únicos recuperados por debajo de `|relevant|` en `Q2` (`9` etiquetas) y `Q5` (`6` etiquetas), se reportan tanto `R@5 Media` como `Norm R@5` (`unique_hits / min(5, |relevant|)`).

## 3. Comparativa frente a la Línea Base `s10.0` (Configuración D)

### Resumen por Configuración

| Configuración | Corpus | Transform | Temporal Decay | P@5 Media | R@5 Media | Norm R@5 | Latencia Mediana (ms) | Latencia p95 (ms) | Transform Mediana (ms) | Embed Mediana (ms) | DB Mediana (ms) | Rerank Mediana (ms) | Consultas < 5 |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Config D `s10.0`** (Línea base, `golden_retrieval_ps10.json`) | `17` presupuestos (`60` frag.) | `False` | `False` | `0.7600` | `0.9000` | `0.9000` | `276.23` | `884.33` | `0.00` | `163.00` | `6.00` | `101.00` | ninguna |
| **D0** (Corpus ampliado + `client_sectors`, sin decay) | `77` presupuestos (`176–255` frag./sector) | `False` | `False` | `0.6400` | `0.4433` | `0.5100` | `592.23` | `947.58` | `0.00` | `186.00` | `16.00` | `379.00` | ninguna |
| **D1** (+ Temporal Decay) | `77` presupuestos (`176–255` frag./sector) | `False` | `True` | `0.9200` | `0.6289` | `0.7200` | `751.73` | `818.45` | `0.00` | `180.00` | `17.00` | `540.00` | ninguna |
| **D2** (+ Query Transform y Decay) | `77` presupuestos (`176–255` frag./sector) | `True` | `True` | `0.9200` | `0.6289` | `0.7200` | `5794.69` | `7390.99` | `4417.00` | `211.00` | `29.00` | `603.00` | ninguna |

### Desglose por Consulta (`D0` / `D1` / `D2`)

| Consulta | D0 P@5 / R@5 / Norm R@5 | D1 P@5 / R@5 / Norm R@5 | D2 P@5 / R@5 / Norm R@5 | Estrategia D2 (`sub_queries`, `transform_ms`) | Presupuestos Recuperados (D0) | Presupuestos Recuperados (D1) | Presupuestos Recuperados (D2) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `Q1` | `0.8000` / `0.7500` / `0.7500` | `1.0000` / `1.0000` / `1.0000` | `1.0000` / `1.0000` / `1.0000` | `decomposition` (`4`, `3544 ms`) | `BUD-2024-001` x2, `TASK-2024-0059`, `TASK-2022-0032`, `TASK-2024-0003` | `BUD-2024-001` x2, `TASK-2024-0059`, `TASK-2024-0003`, `TASK-2024-0038` | `BUD-2024-001` x2, `TASK-2024-0059`, `TASK-2024-0003`, `TASK-2024-0038` |
| `Q2` | `0.8000` / `0.3333` / `0.6000` | `1.0000` / `0.4444` / `0.8000` | `1.0000` / `0.4444` / `0.8000` | `decomposition` (`3`, `531 ms`) | `BUD-2024-005` x2, `TASK-2023-0046`, `TASK-2025-0017`, `TASK-2024-0060` | `BUD-2024-005` x2, `TASK-2025-0017`, `TASK-2025-0025`, `TASK-2024-0060` | `BUD-2024-005` x2, `TASK-2025-0017`, `TASK-2025-0025`, `TASK-2024-0060` |
| `Q3` | `0.4000` / `0.2000` / `0.2000` | `1.0000` / `0.6000` / `0.6000` | `1.0000` / `0.6000` / `0.6000` | `decomposition` (`4`, `6574 ms`) | `BUD-2024-009` x2, `TASK-2022-0036`, `TASK-2023-0048`, `TASK-2022-0039` | `TASK-2025-0053`, `TASK-2025-0011` x2, `TASK-2025-0053`, `BUD-2024-009` | `TASK-2025-0053`, `TASK-2025-0011` x2, `TASK-2025-0053`, `BUD-2024-009` |
| `Q4` | `0.8000` / `0.6000` / `0.6000` | `1.0000` / `0.6000` / `0.6000` | `1.0000` / `0.6000` / `0.6000` | `expansion` (`4`, `4417 ms`) | `BUD-2024-013` x2, `TASK-2023-0022`, `TASK-2024-0016`, `TASK-2025-0042` | `TASK-2025-0042` x2, `BUD-2024-013` x2, `TASK-2024-0016` | `TASK-2025-0042` x2, `BUD-2024-013` x2, `TASK-2024-0016` |
| `Q5` | `0.4000` / `0.3333` / `0.4000` | `0.6000` / `0.5000` / `0.6000` | `0.6000` / `0.5000` / `0.6000` | `decomposition` (`4`, `5310 ms`) | `BUD-2024-003` x2, `BUD-2024-001`, `TASK-2024-0059`, `TASK-2022-0032` | `BUD-2024-003` x2, `BUD-2024-001`, `TASK-2024-0059`, `TASK-2025-0041` | `BUD-2024-003` x2, `BUD-2024-001`, `TASK-2024-0059`, `TASK-2025-0041` |

### Verificación en Vivo de Capacidades `s10.5` y `s10.6`

| Capacidad | Prueba en Vivo | Resultado Observado |
| :--- | :--- | :--- |
| **Router en Cascada (`s10.5`)** | Consultas de presupuesto, reunión, doc técnica y ambigua | Presupuesto/reunión/doc técnica resueltas en Nivel 1 `rules` (`0 ms`, `\$0`); consulta ambigua `"FHIR patient mapping strategy"` resuelta en Nivel 2 `classifier` (`technical_doc`, `5842 ms`, `\$0.0002608`). |
| **Solapamiento OR `tech_stack` (`s10.6`)** | `tech_stack=["django"]` y `tech_stack=["webrtc", "fhir"]` | `["django"]` acotó `filtered_candidates={"historical_budget": 8}` (`empty_reason=threshold_excluded_all` en consulta no relacionada); `["webrtc", "fhir"]` acotó `27` candidatos y devolvió `5/5` fragmentos coincidentes. |
| **`year_min` por Familia (`s10.6`)** | `year_min=2023` sobre `["meeting_transcript", "technical_doc"]` | `filtered_candidates={"meeting_transcript": 8, "technical_doc": 8}`; excluyó la transcripción `2019-06-01` y devolvió `2024-02-14` + `technical_doc`. |
| **Diagnóstico Cardinalidad Cero (`s10.6`)** | `main_technology="COBOL"` | `filtered_candidates={"all": 0}`, `results=0`, `low_confidence=True`, `temporal_decay_applied=False`, emitió `WARNING vector_chunks_searched empty_reason=filters_matched_zero`. |

## 4. Conclusiones

- **El decaimiento temporal (`D1` frente a `D0`) aporta mejoras sustanciales de precisión y recall bajo verdad terreno `year >= 2024`**: Activar `TEMPORAL_DECAY_ENABLED=true` eleva `P@5 Media` de `0.6400` a **`0.9200`** (`+0.2800`), `R@5 Media` de `0.4433` a **`0.6289`** (`+0.1856`) y `Norm R@5` de `0.5100` a **`0.7200`** (`+0.2100`), con `D1` en `751.73 ms` de mediana (`818.45 ms` p95) frente a `D0` en `592.23 ms` (`947.58 ms` p95). En todas las consultas (`Q1`–`Q5`), `D1` reemplaza registros `2022–2023` (`TASK-2022-0032`, `TASK-2023-0046`, `TASK-2022-0036`, `TASK-2023-0048`, `TASK-2022-0039`, `TASK-2023-0022`) por coincidencias `2024–2025` (`TASK-2024-0038`, `TASK-2025-0025`, `TASK-2025-0053`, `TASK-2025-0011`, `TASK-2025-0041`), alcanzando `1.0000` `P@5` en `Q1`–`Q4` y `1.0000` `R@5` en `Q1`.
- **El filtro estricto `client_sectors` elimina la deriva intersectorial en `D2`**: Acotar `D0`–`D2` con `client_sectors=[sector]` (`176–255` candidatos frente a `1,603` totales) impide que las subconsultas descompuestas de `D2` recuperen presupuestos de otros sectores (subiendo `Q1` `D2` de `P@5 = 0.4000` / `R@5 = 0.2500` sin filtro a **`P@5 = 1.0000` / `R@5 = 1.0000`**), igualando exactamente a `D1` en `Q1`–`Q5` (`P@5 Media = 0.9200`, `R@5 Media = 0.6289`, `Norm R@5 = 0.7200`).
- **Escalado de reranking, base de datos y compromiso de latencia en `D2`**: Con el filtro `client_sectors`, la mediana en PostgreSQL baja a `16.00–17.00 ms` (`D0`/`D1`) y `29.00 ms` (`D2`), mientras el reranking en CPU sobre `50` candidatos se mantiene en `379.00–540.00 ms` (`D0`/`D1`) y `603.00 ms` (`D2`). La transformación de consultas (`D2`) añade `4417.00 ms` de latencia mediana de LLM (`5794.69 ms` de mediana, `7390.99 ms` p95), haciendo preferible `transform=False` cuando prima la baja latencia en consultas bien acotadas por sector.
- **Verificación dirigida `s10.5`/`s10.6` y verdad terreno de Sesión 11**: Las cuatro comprobaciones en vivo pasaron (`rules` a `0 ms` / `classifier` a `5842 ms`, solapamiento OR `tech_stack` acotando `8`/`27` candidatos, `year_min=2023` por familia y diagnóstico de cardinalidad cero `filters_matched_zero`). Ampliar [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json) con etiquetas de `meeting_transcript` y `technical_doc` sigue siendo prioridad en la Sesión 11 (`s11.6`) junto a la evaluación RAGAS.
- **Valores por defecto operativos (`true` en las 4 etapas)**: `QUERY_TRANSFORM_ENABLED=true`, `RERANKER_ENABLED=true`, `ROUTING_ENABLED=true` y `TEMPORAL_DECAY_ENABLED=true` quedan activos por defecto en `Settings` y `.env.example` (sobrescribibles por petición mediante `transform`, `rerank`, `routing` y `temporal_decay`).
