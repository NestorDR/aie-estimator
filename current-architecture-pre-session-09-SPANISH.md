# Diagnóstico arquitectónico — Sesión 09 (Pre-Work)

Línea base diagnóstica del pipeline RAG posterior a la Sesión 08 en `aie-estimator`, fundamentada en una traza en vivo de [`examples/transcripts/02_ambiguous.txt`](examples/transcripts/02_ambiguous.txt) contra el corpus en ejecución de PostgreSQL 17 + `pgvector` (`17` presupuestos históricos, `60` chunks) y el backend FastAPI.

---

## 1. Diagrama de la arquitectura actual

> **Nota de alcance**: Este diagrama cubre exclusivamente el pipeline RAG; los componentes propios del flujo CAG estático (`backend/streamlit_app.py`, `api/estimations_router.py`, `api/sessions_router.py`, `generation/cag/`, `generation/conversation/`, `generation/agentic/` y las rutas CAG estáticas en `domain/`) se excluyen intencionalmente.

```mermaid
flowchart TB
    subgraph L1["Capa 1 — Clientes"]
        FE["frontend/ (Planificado — no implementado para RAG)"]
        CLI["Clientes CLI y HTTP\n(query_examples.py, eval_hybrid_search.py,\ntrace_transcript.py, curl)"]
    end

    subgraph L2["Capa 2 — Backend de negocio"]
        BIZ["Backend de negocio externo\n(Frontera no implementada — ausente en el monorepo)"]
    end

    subgraph L3["Capa 3 — Servicio IA (backend/src/aie_estimator/ — Alcance RAG)"]
        subgraph API["Routers HTTP (server.py)"]
            R_ING["api/ingestion_router.py\nPOST /api/v1/ingestion/runs\nGET /api/v1/ingestion/jobs/{job_id}"]
            R_EMB["api/embeddings_router.py\nPOST /api/v1/embeddings/ingest"]
            R_SRC["api/search_router.py\nPOST /api/v1/search (vector | hybrid)"]
        end

        subgraph ING["Ingesta offline (ingestion/)"]
            ORCH["orchestrator.py\n(catalog/, loaders/, parsers/,\ncleaning/, pii/, normalizers/)"]
        end

        subgraph RAG["Núcleo RAG (generation/rag/)"]
            RAG_ING["ingestor.py\nRagIngestor.ingest"]
            CHUNK["chunking/\nJSONStructuralChunker\n(+ estrategias offline)"]
            EMB["embedding/embedder.py\nOpenAIEmbedder\n(embed_one / embed_many)"]
            RET["retriever.py\nSemanticRetriever.search"]
        end

        subgraph PERS["Persistencia (foundation/persistence/)"]
            POOL["database.py + migrate.py\n(AsyncConnectionPool, 0001..0007)"]
            REPOS_ING["repositories/\njobs.py, mappings.py, quarantine.py"]
            REPO_VEC["repositories/vector_store.py\nVectorStoreRepository\n(distancia coseno + híbrido RRF)"]
        end

    end

    STOP["FIN — Aquí termina el pipeline para transcripciones en crudo.
    Devuelve JSON crudo SearchResponse (top-k chunks).
    Sin reformulación de consulta, umbral/reranking,\nensamblado de contexto ni generación RAG de estimaciones."]


    OAI["OpenAI Embeddings API\n(text-embedding-3-small, 1536 dims)"]
    PG[("PostgreSQL 17 + pgvector\npublic.documents, public.chunks\n(halfvec HNSW, metadata GIN,\nEnglish FTS GIN, pg_stat_statements)")]

    FE -. "planificado" .-> BIZ
    BIZ -. "planificado" .-> R_SRC
    CLI -- "JSON / HTTP" --> R_ING
    CLI -- "HistoricalBudget JSON" --> R_EMB
    CLI -- "Transcripción en crudo o consulta" --> R_SRC

    R_ING --> ORCH
    ORCH --> REPOS_ING
    REPOS_ING --> POOL

    R_EMB --> RAG_ING
    RAG_ING -- "I1. fragmentar\npresupuesto" --> CHUNK
    RAG_ING -- "I2. embed\nmany" --> EMB
    RAG_ING -- "I3. persistir\ndoc & chunks" --> REPO_VEC

    R_SRC --> RET
    RET -- "R1. embed\none" --> EMB
    RET -- "R2. consulta\ncoseno ó RRF" --> REPO_VEC
    RET -- "top-k Search\nResponse" --> STOP

    EMB -- "HTTPS" --> OAI
    REPO_VEC --> POOL
    POOL --> PG

    style STOP fill:#fde8e8,stroke:#c53030,stroke-width:2px,color:#742a2a
    style BIZ fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 5 5,color:#4a5568
    style FE fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 5 5,color:#4a5568
```

Cuando hoy llega una transcripción en crudo de una reunión con un cliente, el único endpoint RAG alcanzable es `POST /api/v1/search`. Este endpoint genera el embedding de toda la transcripción literal mediante `OpenAIEmbedder.embed_one`, ejecuta una recuperación top-K sobre `public.chunks` y se detiene devolviendo el JSON crudo `SearchResponse`. (`POST /api/v1/embeddings/ingest` solo acepta payloads estructurados `HistoricalBudget`; `TranscriptTxtParser` y `TopicSegmentationChunker` existen únicamente como utilidades offline no conectadas a un flujo online de estimación.)

---

## 2. Traza anotada de `02_ambiguous.txt`

Ejecutada contra el entorno real: PostgreSQL 17.12 (`pgvector`, migraciones `0001`–`0007`, `17` documentos / `60` chunks distribuidos en `ecommerce`, `finance`, `healthcare` e `industrial`), OpenAI `text-embedding-3-small` (`1536` dimensiones) y FastAPI en ejecución en `http://127.0.0.1:8000`.

### Comandos reproducibles

Desde la raíz del repositorio:

```powershell
uv --directory backend run python scripts/trace_transcript.py --transcript ../examples/transcripts/02_ambiguous.txt --k 5
```

O desde `backend/` usando el wrapper CLI de Windows:

```cmd
auto\trace_transcript.cmd --transcript ..\examples\transcripts\02_ambiguous.txt --k 5
```

---

### Paso 1 — Embeber la transcripción completa

Invoca `OpenAIEmbedder.embed_one` directamente sobre el contenido completo de [`examples/transcripts/02_ambiguous.txt`](examples/transcripts/02_ambiguous.txt) (`3,460` bytes).

#### Respuesta cruda (`step1_embedding`)

```json
{
  "model": "text-embedding-3-small",
  "char_count": 3337,
  "word_count": 560,
  "line_count": 26,
  "token_count": 822,
  "dimensions": 1536,
  "l2_norm": 0.999936,
  "first_component": -0.0032024383544921875,
  "last_component": 0.016448974609375,
  "first_5_components": [
    -0.0032024383544921875,
    0.020477294921875,
    -0.01641845703125,
    -0.029876708984375,
    0.00919342041015625
  ],
  "last_5_components": [
    0.061920166015625,
    0.0168914794921875,
    -0.01459503173828125,
    0.0179595947265625,
    0.016448974609375
  ]
}
```

**Observación**: El vector resultante normalizado a norma unitaria de `1536` dimensiones (`L2 norm = 0.999936`) comprime `822` tokens de conversación heterogénea en un único punto del espacio vectorial. Como aproximadamente la mitad de la transcripción corresponde a conversación informal, marcas de tiempo, anécdotas familiares (la tienda del padre, la sobrina, la esposa, el primo en Francia) y dudas —mientras que cinco necesidades funcionales distintas (tienda online, puntos de fidelización, panel de analítica, pago con tarjeta y correos transaccionales) quedan dispersas entre párrafos—, este único vector promedia todas las intenciones junto con el ruido en lugar de representar con precisión cada requisito.

---

### Paso 2 — Búsqueda semántica (Top-5)

#### Modo principal: `mode="vector"` (`k=5`)

Petición enviada por `scripts/trace_transcript.py`: `POST http://127.0.0.1:8000/api/v1/search` con `{"query": "<full 02_ambiguous.txt>", "k": 5, "mode": "vector"}`.

#### Respuesta cruda (`step2_search_vector`)

```json
{
  "query": "Exploratory meeting — no clear title yet\r\nClient: Rubén Castaño (Manager, Casa Castaño — gourmet food shop)\r\nConsultant: Estimation team\r\nDate: Initial contact\r\n\r\n[00:00:08] Consultant: Hello, Rubén. Tell me, what’s on your mind?\r\n\r\n[00:00:15] Rubén: Well, we’ve been mulling this over for a while, and I’m not really sure where to start—that’s why we called you. We have a traditional brick-and-mortar shop—my father’s—that we’ve been running since ’92. We sell preserves, wines, olive oil, things like that. It’s clear that the world is moving in a different direction and we need to take the leap, but I should tell you right now: we have absolutely no idea about technology.\r\n\r\n[00:01:02] Consultant: No problem at all; that’s what we’re here for. What would you like to achieve?\r\n\r\n[00:01:09] Rubén: Well, ideally, we’d like to sell online—that’s for sure. You know, having people visit, browse the products, and make a purchase. But also... my niece—who knows a lot more about this than I do—tells me that the key these days is customer loyalty. A repeat customer is worth more than ten one-time visitors. I was thinking maybe some kind of points system or a club—something where people can accumulate points and then redeem them. That’s what I’d like. Though I don’t want to make things too complicated right from the start, either.\r\n\r\n[00:02:05] Consultant: Understood. And how do you envision managing it on a day-to-day basis?\r\n\r\n[00:02:12] Rubén: That’s the other thing. I need to be able to see what’s selling. A dashboard—something I can check in the morning with my coffee—to see the day’s orders, which items are moving the fastest, and the current stock levels. Right now, I keep track of all that in a notebook—I’m not kidding! My wife tells me I seem like I’m from the last century. I need something visual—with charts and graphs—to help me make decisions. That part—a control panel—makes perfect sense to me.\r\n\r\n[00:03:01] Rubén: Oh, and one more important thing: people need to be able to pay by card, of course. That’s essential—the payment process has to be easy and secure so that customers don’t drop off at the final step. I’ve heard that a lot of people fill their carts but then don’t complete the purchase; that just can’t happen.\r\n\r\n[00:03:40] Consultant: Absolutely. Do you have any projections for sales volume, target markets, or anything like that?\r\n\r\n[00:03:47] Rubén: Phew, I couldn’t really say. Spain for now, I suppose. Although a cousin of mine in France says that Spanish products practically sell themselves over there—so who knows, maybe later on? But don’t put too much stock in that. And, well, I was also thinking—I don’t know if this is asking too much—but it would be great to send an email whenever someone makes a purchase, just so they know their order is on its way. Little touches, you know? I want the customer to feel well taken care of, just like in a traditional, brick-and-mortar shop.\r\n\r\n[00:04:35] Rubén: Anyway, I don’t want to overwhelm you—I know this is a whole complex world. I just need you—the experts—to tell me what’s possible and roughly what it might cost. I have no idea about software budgets, honestly! Just give me a figure, and we’ll see.\r\n\r\n[00:05:02] Consultant: Don’t worry, Rubén. We’ve noted everything down and will get back to you with a proposal. Thanks.",
  "k": 5,
  "mode": "vector",
  "search_time_ms": 344,
  "results": [
    {
      "chunk_id": 49,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
      "distance": 0.5280999579086972,
      "score": null,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::CART-002",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "high",
        "token_count": 78,
        "component_id": "CART-002",
        "client_sector": "ecommerce",
        "estimated_hours": 140,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 48,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.542886440141592,
      "score": null,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::CATALOG-001",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "token_count": 76,
        "component_id": "CATALOG-001",
        "client_sector": "ecommerce",
        "estimated_hours": 150,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 50,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
      "distance": 0.553713903343878,
      "score": null,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::RECO-003",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "token_count": 78,
        "component_id": "RECO-003",
        "client_sector": "ecommerce",
        "estimated_hours": 110,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 51,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
      "distance": 0.5713050501793084,
      "score": null,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::STORE-004",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "low",
        "token_count": 72,
        "component_id": "STORE-004",
        "client_sector": "ecommerce",
        "estimated_hours": 60,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 58,
      "document_id": 34,
      "chunk_type": "budget_component",
      "content": "[Project: Grocery delivery app with slot booking and route optimization]\n[Client sector: ecommerce | Year: 2024 | Main tech: go]\n\nComponent: Real-time inventory sync\nDescription: Near-real-time inventory synchronization from store systems with out-of-stock substitution suggestions.\nTech stack: go, kafka\nComplexity: medium\nEstimated hours: 120",
      "distance": 0.5751245139095463,
      "score": null,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-007::INV-003",
        "strategy": "structural",
        "budget_id": "BUD-2024-007",
        "complexity": "medium",
        "token_count": 71,
        "component_id": "INV-003",
        "client_sector": "ecommerce",
        "estimated_hours": 120,
        "main_technology": "go"
      }
    }
  ]
}
```

**Observación**: Las distancias coseno quedan muy comprimidas en una franja intermedia (`0.5281` a `0.5751`, amplitud total de `0.0470`) al comparar una transcripción conversacional de `822` tokens contra chunks estructurales de `71`–`78` tokens. Aunque los 5 chunks pertenecen al sector `ecommerce`, 4 de los 5 provienen de un único presupuesto enterprise headless (`BUD-2024-005`), desplazando referencias MVP más simples (`BUD-2024-017`) y dejando completamente sin cubrir tres requisitos explícitos (panel de analítica, programa de puntos y correos transaccionales).

---

#### Comparativa secundaria: `mode="hybrid"` (`k=5`, RRF + English FTS)

Petición enviada por `scripts/trace_transcript.py`: `POST http://127.0.0.1:8000/api/v1/search` con `{"query": "<full 02_ambiguous.txt>", "k": 5, "mode": "hybrid"}`.

#### Respuesta cruda (`step2_search_hybrid`)

```json
{
  "query": "Exploratory meeting — no clear title yet\r\nClient: Rubén Castaño (Manager, Casa Castaño — gourmet food shop)\r\nConsultant: Estimation team\r\nDate: Initial contact\r\n\r\n[00:00:08] Consultant: Hello, Rubén. Tell me, what’s on your mind?\r\n\r\n[00:00:15] Rubén: Well, we’ve been mulling this over for a while, and I’m not really sure where to start—that’s why we called you. We have a traditional brick-and-mortar shop—my father’s—that we’ve been running since ’92. We sell preserves, wines, olive oil, things like that. It’s clear that the world is moving in a different direction and we need to take the leap, but I should tell you right now: we have absolutely no idea about technology.\r\n\r\n[00:01:02] Consultant: No problem at all; that’s what we’re here for. What would you like to achieve?\r\n\r\n[00:01:09] Rubén: Well, ideally, we’d like to sell online—that’s for sure. You know, having people visit, browse the products, and make a purchase. But also... my niece—who knows a lot more about this than I do—tells me that the key these days is customer loyalty. A repeat customer is worth more than ten one-time visitors. I was thinking maybe some kind of points system or a club—something where people can accumulate points and then redeem them. That’s what I’d like. Though I don’t want to make things too complicated right from the start, either.\r\n\r\n[00:02:05] Consultant: Understood. And how do you envision managing it on a day-to-day basis?\r\n\r\n[00:02:12] Rubén: That’s the other thing. I need to be able to see what’s selling. A dashboard—something I can check in the morning with my coffee—to see the day’s orders, which items are moving the fastest, and the current stock levels. Right now, I keep track of all that in a notebook—I’m not kidding! My wife tells me I seem like I’m from the last century. I need something visual—with charts and graphs—to help me make decisions. That part—a control panel—makes perfect sense to me.\r\n\r\n[00:03:01] Rubén: Oh, and one more important thing: people need to be able to pay by card, of course. That’s essential—the payment process has to be easy and secure so that customers don’t drop off at the final step. I’ve heard that a lot of people fill their carts but then don’t complete the purchase; that just can’t happen.\r\n\r\n[00:03:40] Consultant: Absolutely. Do you have any projections for sales volume, target markets, or anything like that?\r\n\r\n[00:03:47] Rubén: Phew, I couldn’t really say. Spain for now, I suppose. Although a cousin of mine in France says that Spanish products practically sell themselves over there—so who knows, maybe later on? But don’t put too much stock in that. And, well, I was also thinking—I don’t know if this is asking too much—but it would be great to send an email whenever someone makes a purchase, just so they know their order is on its way. Little touches, you know? I want the customer to feel well taken care of, just like in a traditional, brick-and-mortar shop.\r\n\r\n[00:04:35] Rubén: Anyway, I don’t want to overwhelm you—I know this is a whole complex world. I just need you—the experts—to tell me what’s possible and roughly what it might cost. I have no idea about software budgets, honestly! Just give me a figure, and we’ll see.\r\n\r\n[00:05:02] Consultant: Don’t worry, Rubén. We’ve noted everything down and will get back to you with a proposal. Thanks.",
  "k": 5,
  "mode": "hybrid",
  "search_time_ms": 578,
  "results": [
    {
      "chunk_id": 49,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Cart and checkout service\nDescription: Stateless cart service with promotion engine, tax calculation and a checkout orchestration that integrates the payment provider.\nTech stack: node, redis, postgresql\nComplexity: high\nEstimated hours: 140",
      "distance": 0.5280565545015037,
      "score": 0.01639344262295082,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::CART-002",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "high",
        "token_count": 78,
        "component_id": "CART-002",
        "client_sector": "ecommerce",
        "estimated_hours": 140,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 48,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Product catalog API\nDescription: GraphQL catalog API with faceted search, inventory availability and multi-currency pricing backed by Elasticsearch.\nTech stack: node, graphql, elasticsearch\nComplexity: medium\nEstimated hours: 150",
      "distance": 0.5428406810484603,
      "score": 0.016129032258064516,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::CATALOG-001",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "token_count": 76,
        "component_id": "CATALOG-001",
        "client_sector": "ecommerce",
        "estimated_hours": 150,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 50,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Personalized recommendations\nDescription: Collaborative-filtering recommendations served from a feature store and exposed as a low-latency API for product and cart pages.\nTech stack: node, redis\nComplexity: medium\nEstimated hours: 110",
      "distance": 0.5536596195299891,
      "score": 0.015873015873015872,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::RECO-003",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "medium",
        "token_count": 78,
        "component_id": "RECO-003",
        "client_sector": "ecommerce",
        "estimated_hours": 110,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 51,
      "document_id": 32,
      "chunk_type": "budget_component",
      "content": "[Project: Headless e-commerce storefront with personalized recommendations]\n[Client sector: ecommerce | Year: 2024 | Main tech: node]\n\nComponent: Storefront PWA\nDescription: Progressive web app storefront consuming the headless APIs with server-side rendering for SEO.\nTech stack: next_js, react\nComplexity: low\nEstimated hours: 60",
      "distance": 0.5712672539021431,
      "score": 0.015625,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-005::STORE-004",
        "strategy": "structural",
        "budget_id": "BUD-2024-005",
        "complexity": "low",
        "token_count": 72,
        "component_id": "STORE-004",
        "client_sector": "ecommerce",
        "estimated_hours": 60,
        "main_technology": "node"
      }
    },
    {
      "chunk_id": 58,
      "document_id": 34,
      "chunk_type": "budget_component",
      "content": "[Project: Grocery delivery app with slot booking and route optimization]\n[Client sector: ecommerce | Year: 2024 | Main tech: go]\n\nComponent: Real-time inventory sync\nDescription: Near-real-time inventory synchronization from store systems with out-of-stock substitution suggestions.\nTech stack: go, kafka\nComplexity: medium\nEstimated hours: 120",
      "distance": 0.5750986586212028,
      "score": 0.015384615384615385,
      "metadata": {
        "year": 2024,
        "chunk_id": "BUD-2024-007::INV-003",
        "strategy": "structural",
        "budget_id": "BUD-2024-007",
        "complexity": "medium",
        "token_count": 71,
        "component_id": "INV-003",
        "client_sector": "ecommerce",
        "estimated_hours": 120,
        "main_technology": "go"
      }
    }
  ]
}
```

**Observación**: La búsqueda híbrida devuelve exactamente los mismos 5 chunks en el mismo orden, con puntuaciones RRF idénticas al ranking puramente vectorial (`1/(60+1) = 0.016393` hasta `1/(60+5) = 0.015385`). Como `plainto_tsquery('english', query)` une con `AND` cada término no vacío de la transcripción de `822` tokens (`mulling`, `niece`, `coffee`, `notebook`, `wife`, `cousin`, `France`, `preserves`, `wines`), la rama FTS no encuentra coincidencias y el modo híbrido se degrada silenciosamente a búsqueda vectorial pura añadiendo latencia (`578 ms` frente a `344 ms`).

---

### Paso 3 — Evaluación de relevancia por chunk devuelto

Rubén Castaño (Casa Castaño, tienda de alimentación gourmet) solicita cinco capacidades concretas con un alcance inicial sencillo para España: (1) tienda/catálogo online, (2) programa sencillo de puntos o club de fidelización, (3) panel visual de ventas y stock, (4) pago con tarjeta sin fricción y (5) correos automáticos de confirmación y envío de pedidos.

| Posición | Chunk ID (`budget_id`) | Sector | Componente y resumen de alcance | Distancia vectorial | Veredicto de relevancia |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **1** | `BUD-2024-005::CART-002` (`chunk_id=49`) | `ecommerce` | *Cart and checkout service* — carrito stateless, motor de promociones, cálculo de impuestos y orquestación de checkout con pasarela de pago (`node/redis/postgresql`, `140h`, `high`). | `0.5281` | **Relevante (alcance sobredimensionado)**: Responde directamente a la necesidad central de carrito y pago seguro con tarjeta, aunque la arquitectura stateless con motor de promociones excede el primer lanzamiento de una tienda pequeña. |
| **2** | `BUD-2024-005::CATALOG-001` (`chunk_id=48`) | `ecommerce` | *Product catalog API* — API GraphQL de catálogo con búsqueda facetada, disponibilidad de inventario y precios multimoneda sobre Elasticsearch (`150h`, `medium`). | `0.5429` | **Parcialmente relevante (sobreingeniería)**: Cubre consulta de productos y visibilidad de stock, pero la búsqueda facetada con Elasticsearch y el soporte multimoneda superan con creces una tienda gourmet en un solo país. |
| **3** | `BUD-2024-005::RECO-003` (`chunk_id=50`) | `ecommerce` | *Personalized recommendations* — recomendaciones ML por filtrado colaborativo servidas desde un feature store (`node/redis`, `110h`, `medium`). | `0.5537` | **No relevante**: Rubén nunca pidió recomendaciones personalizadas con ML; este chunk entra en el top-5 por afinidad de cabecera de proyecto con `BUD-2024-005`, no por intención del cliente. |
| **4** | `BUD-2024-005::STORE-004` (`chunk_id=51`) | `ecommerce` | *Storefront PWA* — storefront headless en Next.js/React con SSR para SEO (`60h`, `low`). | `0.5713` | **Relevante**: Encaja con el requisito de escaparate online para clientes finales con un esfuerzo razonable (`60h`), aunque acoplado a la misma arquitectura headless de las posiciones 1–3. |
| **5** | `BUD-2024-007::INV-003` (`chunk_id=58`) | `ecommerce` | *Real-time inventory sync* — sincronización de inventario en tiempo casi real con Go + Kafka y sugerencias de sustitución en una app de entrega de supermercado (`120h`, `medium`). | `0.5751` | **Débilmente relevante**: Toca inventario del sector alimentación, lo que conecta vagamente con el control de stock de Rubén, pero la sincronización con Kafka desde sistemas de tienda no encaja con un negocio que lleva el control en cuaderno y pide un panel visual. |

**Resumen de cambios en modo híbrido**: Cero cambios de posición (`delta = 0` en los 5 chunks). Ninguno de los dos modos recupera chunks que cubran un panel de analítica de ventas/stock, un módulo de puntos de fidelización ni notificaciones transaccionales por correo, y tampoco aparecen en el top-5 los componentes del presupuesto más sencillo del corpus (`BUD-2024-017`, *Bare-bones e-commerce MVP*).

---

## TODO 3. Diagnóstico: cinco fallos identificados

---

## TODO 4. Propuesta de evolución arquitectónica
