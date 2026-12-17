# Comparativa de Recuperación y Re-ranking con Cross-Encoder (A/B/C/D)

## 1. Configuración del Benchmark y Reproducibilidad

- **Corpus**: `17` presupuestos históricos (`60` fragmentos estructurales) de [`budgets_sample.json`](backend/data/samples/budgets_sample.json) almacenados en PostgreSQL `pgvector/pgvector:pg17`.
- **Golden Set**: `5` consultas en inglés anotadas por `budget_id` en [`golden_retrieval_s10.json`](backend/data/samples/golden_retrieval_s10.json).
- **CLI de Benchmark**: [`eval_reranking_s10.py`](backend/scripts/eval_reranking_s10.py) (wrapper: [`eval_reranking_s10.cmd`](backend/auto/eval_reranking_s10.cmd)), ejecutando `SemanticRetriever.search` en proceso (`uv --directory backend run python scripts/eval_reranking_s10.py`).
- **Modelo de Embeddings**: `text-embedding-3-small` (`1536` dimensiones).
- **Modelo de Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2` (inferencia local en CPU).
- **Carga en Frío del Reranker**: `6024.52 ms` (medida una vez mediante `reranker.score("warmup query", ["warmup document"])` antes de las ejecuciones cronometradas).
- **Protocolo de Ejecución**: `k = 5`, `1` ejecución de calentamiento descartada + `3` ejecuciones medidas en caliente por cada par `(configuración, consulta)` (`15` muestras medidas por configuración).
- **Valores por Defecto de Recuperación**: `distance_threshold = 0.6`, `max_chunks_per_budget = 2`, `recall_top_k = 50`, `rrf_k = 60`, `hnsw.ef_search = 40`.
- **Comprobación de Truncado por Umbral**: `0` consultas devolvieron menos de `5` fragmentos bajo `distance_threshold = 0.6` en las cuatro configuraciones (`Queries < 5: none`).

## 2. Golden Set Artesanal de 5 Consultas

| ID | Sector | Consulta (texto original evaluado) | Etiquetas `budget_id` Relevantes |
| :--- | :--- | :--- | :--- |
| `Q1` | finance | Mobile banking application with OAuth 2.0 authentication, PSD2 open banking compliance, and a transaction ledger. | `BUD-2024-001`, `BUD-2024-003` |
| `Q2` | ecommerce | Headless e-commerce storefront with a product catalog, shopping cart checkout, and personalized product recommendations. | `BUD-2024-005`, `BUD-2024-006`, `BUD-2024-007`, `BUD-2024-017` |
| `Q3` | healthcare | Telemedicine platform for patient appointment scheduling and video consultations with HL7 FHIR integration and clinical records. | `BUD-2024-009`, `BUD-2024-010` |
| `Q4` | industrial | Industrial IoT platform ingesting sensor telemetry for predictive maintenance and SCADA equipment monitoring in a factory. | `BUD-2024-013`, `BUD-2024-015` |
| `Q5` | finance | Real-time payments gateway with fraud detection, settlement reconciliation, and a transaction ledger. | `BUD-2024-003`, `BUD-2024-001` |

## 3. Comparativa A/B/C/D y Desglose por Consulta

### Resumen por Configuración

| Configuración | Modo | Rerank | P@5 Media | R@5 Media | Latencia Mediana (ms) | Latencia p95 (ms) | Embed Mediana (ms) | DB Mediana (ms) | Rerank Mediana (ms) | Consultas < 5 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **A** (Vector, sin rerank) | `vector` | `False` | `0.7200` | `0.9000` | `179.45` | `337.05` | `173.00` | `5.00` | `0.00` | ninguna |
| **B** (Híbrida, sin rerank) | `hybrid` | `False` | `0.7200` | `0.9000` | `176.36` | `199.42` | `167.00` | `6.00` | `0.00` | ninguna |
| **C** (Vector + Rerank) | `vector` | `True` | `0.7600` | `0.9000` | `266.69` | `858.73` | `164.00` | `5.00` | `89.00` | ninguna |
| **D** (Híbrida + Rerank) | `hybrid` | `True` | `0.7600` | `0.9000` | `276.23` | `884.33` | `163.00` | `6.00` | `101.00` | ninguna |

### Desglose por Consulta (Precision@5 y Presupuestos Recuperados)

| Consulta | A/B P@5 | C/D P@5 | A/B R@5 | C/D R@5 | Presupuestos Recuperados (A/B) | Presupuestos Recuperados (C/D) |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `Q1` | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `BUD-2024-001`, `BUD-2024-001`, `BUD-2024-003`, `BUD-2024-003`, `BUD-2024-002` | `BUD-2024-001`, `BUD-2024-001`, `BUD-2024-016`, `BUD-2024-003`, `BUD-2024-003` |
| `Q2` | `0.8000` | `0.8000` | `0.5000` | `0.5000` | `BUD-2024-005`, `BUD-2024-005`, `BUD-2024-017`, `BUD-2024-017`, `BUD-2024-008` | `BUD-2024-005`, `BUD-2024-005`, `BUD-2024-017`, `BUD-2024-017`, `BUD-2024-008` |
| `Q3` | `0.6000` | **`0.8000`** | `1.0000` | `1.0000` | `BUD-2024-009`, `BUD-2024-009`, `BUD-2024-012`, `BUD-2024-010`, `BUD-2024-011` | `BUD-2024-009`, `BUD-2024-009`, `BUD-2024-010`, `BUD-2024-012`, `BUD-2024-010` |
| `Q4` | `0.8000` | `0.8000` | `1.0000` | `1.0000` | `BUD-2024-013`, `BUD-2024-013`, `BUD-2024-015`, `BUD-2024-014`, `BUD-2024-015` | `BUD-2024-013`, `BUD-2024-013`, `BUD-2024-015`, `BUD-2024-010`, `BUD-2024-015` |
| `Q5` | `0.6000` | `0.6000` | `1.0000` | `1.0000` | `BUD-2024-003`, `BUD-2024-003`, `BUD-2024-001`, `BUD-2024-006`, `BUD-2024-006` | `BUD-2024-003`, `BUD-2024-003`, `BUD-2024-001`, `BUD-2024-006`, `BUD-2024-006` |

- `Q3` (healthcare) impulsó la mejora de precisión: el cross-encoder promovió un segundo fragmento de `BUD-2024-010` al top-5 por delante de `BUD-2024-011` y subió `BUD-2024-010` del puesto 4 al puesto 3 (`P@5`: `0.6000` -> `0.8000`).
- `Q2` (ecommerce) quedó limitado a `R@5 = 0.5000` en las cuatro configuraciones porque `max_chunks_per_budget = 2` con `k = 5` asigna `4` de los `5` huecos a `BUD-2024-005` (`x2`) y `BUD-2024-017` (`x2`), dejando como máximo `1` hueco para los otros dos presupuestos relevantes (`BUD-2024-006`, `BUD-2024-007`).
- `Q1` dominó la latencia p95 (`852.41 ms` en C, `883.23 ms` en D) porque recuperó el mayor conjunto de candidatos (`17` fragmentos frente a `10`–`14` en `Q2`–`Q5`) para la puntuación en CPU del cross-encoder.

## 4. Conclusiones

Se recomienda adoptar la **Configuración D (`hybrid` + reranking con cross-encoder)** para `aie-estimator`. Activar `cross-encoder/ms-marco-MiniLM-L-6-v2` elevó la `Precision@5` media de `0.7200` a `0.7600` (`+5.6%` relativo) manteniendo una `Recall@5` media de `0.9000`, con un coste mediano en caliente de `101 ms` (`p95` extremo a extremo de `884 ms`). Dado que la generación completa de una estimación con LLM tarda entre `3` y `15 s`, ese sobrecoste de `~100 ms` es despreciable y se justifica por la mayor calidad de los fragmentos históricos inyectados en el prompt. La búsqueda híbrida solo añade `1 ms` de mediana en base de datos frente a búsqueda vectorial (`6 ms` frente a `5 ms`) mientras preserva la coincidencia exacta para términos técnicos y estándares (`PSD2`, `HL7 FHIR`, `SCADA`, `OAuth 2.0`), y la carga en frío de `6024.52 ms` se paga una sola vez por proceso al cachear `CrossEncoderReranker`.
