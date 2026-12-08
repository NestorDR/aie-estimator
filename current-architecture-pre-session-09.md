# Architectural Diagnosis — Session 09 (Pre-Work)

Diagnostic baseline of the post-Session 08 RAG pipeline in `aie-estimator`, grounded in a live trace of [`examples/transcripts/02_ambiguous.txt`](examples/transcripts/02_ambiguous.txt) against the running PostgreSQL 17 + `pgvector` corpus (`17` historical budgets, `60` chunks) and FastAPI backend.

---

## 1. Current Architecture Diagram

> **Scope Note**: This diagram covers the RAG pipeline exclusively; static CAG-only components (`backend/streamlit_app.py`, `api/estimations_router.py`, `api/sessions_router.py`, `generation/cag/`, `generation/conversation/`, `generation/agentic/`, and static CAG `domain/` routes) are intentionally excluded.

```mermaid
flowchart TB
    subgraph L1["Layer 1 — Clients"]
        FE["frontend/ (Planned — not implemented for RAG)"]
        CLI["CLI & HTTP Clients\n(query_examples.py, eval_hybrid_search.py,\ntrace_transcript.py, curl)"]
    end

    subgraph L2["Layer 2 — Business Backend"]
        BIZ["External Business Backend\n(Unimplemented boundary — absent in monorepo)"]
    end

    subgraph L3["Layer 3 — AI Service (backend/src/aie_estimator/ — RAG Scope)"]
        subgraph API["HTTP Routers (server.py)"]
            R_ING["api/ingestion_router.py\nPOST /api/v1/ingestion/runs\nGET /api/v1/ingestion/jobs/{job_id}"]
            R_EMB["api/embeddings_router.py\nPOST /api/v1/embeddings/ingest"]
            R_SRC["api/search_router.py\nPOST /api/v1/search (vector | hybrid)"]
        end

        subgraph ING["Offline Ingestion (ingestion/)"]
            ORCH["orchestrator.py\n(catalog/, loaders/, parsers/,\ncleaning/, pii/, normalizers/)"]
        end

        subgraph RAG["RAG Core (generation/rag/)"]
            RAG_ING["ingestor.py\nRagIngestor.ingest"]
            CHUNK["chunking/\nJSONStructuralChunker\n(+ offline strategies)"]
            EMB["embedding/embedder.py\nOpenAIEmbedder\n(embed_one / embed_many)"]
            RET["retriever.py\nSemanticRetriever.search"]
        end

        subgraph PERS["Persistence (foundation/persistence/)"]
            POOL["database.py + migrate.py\n(AsyncConnectionPool, 0001..0007)"]
            REPOS_ING["repositories/\njobs.py, mappings.py, quarantine.py"]
            REPO_VEC["repositories/vector_store.py\nVectorStoreRepository\n(cosine distance + RRF hybrid)"]
        end

    end

    STOP["STOP — Pipeline Ends Here for Raw Transcripts
    Returns raw SearchResponse JSON (top-k chunks).
    No query reformulation, threshold/reranking,\ncontext augmentation, or RAG estimate generation."]

    OAI["OpenAI Embeddings API\n(text-embedding-3-small, 1536 dims)"]
    PG[("PostgreSQL 17 + pgvector\npublic.documents, public.chunks\n(halfvec HNSW, metadata GIN,\nEnglish FTS GIN, pg_stat_statements)")]

    FE -. "planned" .-> BIZ
    BIZ -. "planned" .-> R_SRC
    CLI -- "JSON / HTTP" --> R_ING
    CLI -- "HistoricalBudget JSON" --> R_EMB
    CLI -- "Raw transcript or query" --> R_SRC

    R_ING --> ORCH
    ORCH --> REPOS_ING
    REPOS_ING --> POOL

    R_EMB --> RAG_ING
    RAG_ING -- "I1. split\nbudget" --> CHUNK
    RAG_ING -- "I2. embed\nmany" --> EMB
    RAG_ING -- "I3. persist\ndoc & chunks" --> REPO_VEC

    R_SRC --> RET
    RET -- "R1. embed\none" --> EMB
    RET -- "R2. cosine or\nRRF query" --> REPO_VEC
    RET -- "top-k Search\nResponse" --> STOP

    EMB -- "HTTPS" --> OAI
    REPO_VEC --> POOL
    POOL --> PG

    style STOP fill:#fde8e8,stroke:#c53030,stroke-width:2px,color:#742a2a
    style BIZ fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 5 5,color:#4a5568
    style FE fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 5 5,color:#4a5568
```

When a raw client meeting transcript arrives today, the only reachable RAG endpoint is `POST /api/v1/search`. It embeds the entire raw transcript verbatim via `OpenAIEmbedder.embed_one`, runs top-K retrieval against `public.chunks`, and stops at returning raw `SearchResponse` JSON. (`POST /api/v1/embeddings/ingest` only accepts structured `HistoricalBudget` payloads; `TranscriptTxtParser` and `TopicSegmentationChunker` exist only as offline utilities not wired to an online estimation flow.)

---

## 2. Annotated Trace of `02_ambiguous.txt`

Executed against the live stack: PostgreSQL 17.12 (`pgvector`, migrations `0001`–`0007`, `17` documents / `60` chunks across `ecommerce`, `finance`, `healthcare`, and `industrial`), OpenAI `text-embedding-3-small` (`1536` dimensions), and FastAPI running at `http://127.0.0.1:8000`.

### Reproducible Commands

From the repository root:

```powershell
uv --directory backend run python scripts/trace_transcript.py --transcript ../examples/transcripts/02_ambiguous.txt --k 5
```

Or from `backend/` using the Windows CLI wrapper:

```cmd
auto\trace_transcript.cmd --transcript ..\examples\transcripts\02_ambiguous.txt --k 5
```

---

### Step 1 — Embed the Full Transcript

Calls `OpenAIEmbedder.embed_one` directly on the full contents of [`examples/transcripts/02_ambiguous.txt`](examples/transcripts/02_ambiguous.txt) (`3,460` bytes).

#### Raw Output (`step1_embedding`)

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

**Observation**: The resulting unit-normalized `1536`-dimensional vector (`L2 norm = 0.999936`) compresses `822` tokens of mixed conversation into a single point in embedding space. Because roughly half of the transcript is small talk, timestamps, family anecdotes (father's shop, niece, wife, cousin in France), and hesitation—while five distinct functional needs (storefront, loyalty points, analytics dashboard, card checkout, order emails) are scattered across paragraphs—the single vector averages all intents and noise together rather than representing any individual requirement cleanly.

---

### Step 2 — Semantic Search (Top-5)

#### Primary Mode: `mode="vector"` (`k=5`)

Request sent by `scripts/trace_transcript.py`: `POST http://127.0.0.1:8000/api/v1/search` with `{"query": "<full 02_ambiguous.txt>", "k": 5, "mode": "vector"}`.

#### Raw Response (`step2_search_vector`)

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

**Observation**: Cosine distances are tightly compressed in a middling band (`0.5281` to `0.5751`, total spread `0.0470`) because an `822`-token conversational transcript is compared against `71`–`78`-token structured component chunks. While all 5 chunks land in the `ecommerce` sector, 4 of the 5 come from a single enterprise headless budget (`BUD-2024-005`), crowding out simpler MVP references (`BUD-2024-017`) and leaving three explicit requirements (analytics dashboard, loyalty points, transactional emails) completely uncovered.

---

#### Secondary Comparison: `mode="hybrid"` (`k=5`, RRF + English FTS)

Request sent by `scripts/trace_transcript.py`: `POST http://127.0.0.1:8000/api/v1/search` with `{"query": "<full 02_ambiguous.txt>", "k": 5, "mode": "hybrid"}`.

#### Raw Response (`step2_search_hybrid`)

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

**Observation**: Hybrid search returns the exact same 5 chunks in the exact same order, with RRF scores matching pure vector-only ranks (`1/(60+1) = 0.016393` through `1/(60+5) = 0.015385`). Because `plainto_tsquery('english', query)` AND-joins every non-stopword token in the `822`-token transcript (`mulling`, `niece`, `coffee`, `notebook`, `wife`, `cousin`, `France`, `preserves`, `wines`), the FTS branch matches zero chunks and hybrid retrieval silently degrades to pure vector search while adding latency (`578 ms` vs. `344 ms`).

---

### Step 3 — Per-Chunk Relevance Evaluation

Rubén Castaño (Casa Castaño, gourmet food shop) asks for five concrete capabilities kept simple for a first launch in Spain: (1) online storefront/catalog, (2) simple loyalty points/club, (3) visual sales and stock dashboard, (4) low-friction card payment checkout, and (5) automated order confirmation/shipping emails.

| Rank | Chunk ID (`budget_id`) | Sector | Component & Scope Summary | Vector Distance | Relevance Verdict |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **1** | `BUD-2024-005::CART-002` (`chunk_id=49`) | `ecommerce` | *Cart and checkout service* — stateless cart, promotion engine, tax calculation, payment provider orchestration (`node/redis/postgresql`, `140h`, `high`). | `0.5281` | **Relevant (scope-heavy)**: Directly maps to Rubén's core need for cart and secure card payment checkout, though the enterprise stateless/promotion architecture over-scopes a small shop's first launch. |
| **2** | `BUD-2024-005::CATALOG-001` (`chunk_id=48`) | `ecommerce` | *Product catalog API* — GraphQL catalog with faceted search, inventory availability, multi-currency pricing on Elasticsearch (`150h`, `medium`). | `0.5429` | **Partially relevant (over-engineered)**: Covers product browsing and stock visibility, but Elasticsearch faceted search and multi-currency pricing far exceed a single-country gourmet shop. |
| **3** | `BUD-2024-005::RECO-003` (`chunk_id=50`) | `ecommerce` | *Personalized recommendations* — collaborative-filtering ML recommendations from a feature store (`node/redis`, `110h`, `medium`). | `0.5537` | **Not relevant**: Rubén never asked for ML product recommendations; this chunk enters top-5 due to project-header affinity with `BUD-2024-005` rather than client intent. |
| **4** | `BUD-2024-005::STORE-004` (`chunk_id=51`) | `ecommerce` | *Storefront PWA* — headless Next.js/React storefront with SSR (`60h`, `low`). | `0.5713` | **Relevant**: Matches the customer-facing online storefront requirement at a reasonable effort level (`60h`), though tied to the same headless architecture as ranks 1–3. |
| **5** | `BUD-2024-007::INV-003` (`chunk_id=58`) | `ecommerce` | *Real-time inventory sync* — Go + Kafka store-system sync with out-of-stock substitutions from a grocery delivery app (`120h`, `medium`). | `0.5751` | **Weakly relevant**: Touches food/grocery inventory, which loosely relates to Rubén's stock tracking, but Kafka-based store-system sync does not match a manual-notebook shop wanting a visual dashboard. |

**Hybrid Mode Shift Summary**: Zero rank changes (`delta = 0` for all 5 chunks). Neither mode retrieves any chunk covering a sales/stock analytics dashboard, a customer loyalty points module, or transactional email notifications, nor does either mode surface the corpus's simpler `BUD-2024-017` (*Bare-bones e-commerce MVP*) components.

---

## 3. Diagnosis: Five Identified Failures

### Failure 1 — Single-Vector Dilution and Distance Compression on Raw Multi-Intent Transcripts

- **Observed problem:** Embedding the full `822`-token (`3,337`-char) `02_ambiguous.txt` transcript into one `1536`-dimensional vector (`L2 norm = 0.999936`) compresses all top-5 cosine distances against `71`–`78`-token component chunks into a narrow `0.0470` band (`0.5281`–`0.5751`), returning zero chunks for three of Rubén's five explicit needs (visual sales/stock dashboard, loyalty points, automated order emails) even though `BUD-2024-017::MVP-005` (*Order email*, `12h`), `BUD-2024-001::NOTIF-004` (*Push and email notifications*, `60h`), `BUD-2024-003::DASH-004` (*Merchant dashboard*, `60h`), and `BUD-2024-014::KPI-004` (*Operations KPI reporting*, `50h`) exist in the corpus; moreover, in `mode="hybrid"`, `plainto_tsquery` AND-joins all conversational words, matching `0` chunks so RRF degrades to pure vector order (`delta = 0`, `578 ms` vs. `344 ms`).
- **Probable cause:** `POST /api/v1/search` embeds and lexically queries raw conversational text verbatim via `OpenAIEmbedder.embed_one` and `plainto_tsquery('english', query)`, averaging timestamps, greetings, and family anecdotes with five distinct functional requirements into a single point in embedding space.
- **Proposed solution:** Introduce a **Transcript Pre-Processor & Extract Metadata-Filter** stage before retrieval to strip conversational noise and decompose the transcript into focused, per-capability sub-queries.

### Failure 2 — Missing Source Traceability Across Documents, Chunks, and Estimates

- **Observed problem:** `POST /api/v1/search` returns only internal numeric keys (`document_id: 32` for `chunk_id: 48`–`51`; `document_id: 34` for `chunk_id: 58`) without parent `documents.source_path` or document provenance metadata, and no downstream mechanism records which specific documents and chunks were selected, discarded, or actually used to justify an estimate (requiring manual cross-referencing against `budgets_sample.json` in Step 3 to verify budget scope and sector context).
- **Probable cause:** `SearchResult` exposes chunk-level fields without parent-document provenance, and the pipeline lacks a structured lineage and citation contract connecting retrieved `documents`/`chunks` through context preparation into the generated estimate.
- **Proposed solution:** Propagate explicit source references (`document_id`, `chunk_id`, `source_path`, `budget_id`, `component_id`) through **Context Enrichment** into the **Estimate Generator** so every estimate output deterministically records which documents and chunks grounded each estimated item.

### Failure 3 — Unconstrained Top-K: No Distance Cutoff, Single-Budget Dominance, and Scope-Tier Mismatch

- **Observed problem:** Top-5 unconditionally fills all `5` slots in the `0.5281`–`0.5751` band, with `4` of the `5` chunks (`chunk_id=49, 48, 50, 51`) coming from a single enterprise headless budget (`BUD-2024-005`, `460h` total), pulling in irrelevant `BUD-2024-005::RECO-003` (*Personalized recommendations* ML feature store, `110h`, `0.5537`) via shared project-header affinity and weakly relevant `BUD-2024-007::INV-003` (`120h`, `0.5751`), while completely excluding the corpus's simpler `BUD-2024-017` (*QuickShop MVP*, `160h` total).
- **Probable cause:** `SemanticRetriever.search` enforces no maximum cosine-distance threshold and no per-budget diversity cap or relevance reranking, while `SearchFilters` remains `None` because nothing extracts sector or scope-tier constraints from the transcript.
- **Proposed solution:** Combine extracted metadata filters from the **Transcript Pre-Processor & Extract Metadata-Filter** with a post-retrieval **Result Filter & Selector** stage that drops low-confidence hits, caps per-budget concentration, and selects the best-matched components across sub-queries.

### Failure 4 — Missing Context Enrichment, Parent-Budget Context, and Corpus-Deficiencies Detection

- **Observed problem:** Step 2 returns a flat JSON array of `5` isolated component chunks without parent-budget totals or client geography (`documents.metadata` stores `total_estimated_hours` and `country`, omitted from `SearchResult.metadata`), and provides no signal when a client requirement has zero evidence anywhere in the corpus (verified: `0` of `60` chunks across all `17` budgets cover a loyalty points or club module).
- **Probable cause:** The RAG pipeline has no context-preparation stage to consolidate selected chunks, attach parent-budget summaries, or compare extracted client requirements against retrieved evidence to flag uncovered items.
- **Proposed solution:** Add a **Context Enrichment** stage between selection and generation to merge selected chunks, attach parent-budget metadata from PostgreSQL, and explicitly mark requirements with no corpus backing as evidence gaps.

### Failure 5 — Pipeline Terminates at Raw Chunks with No Grounded Estimate Generation

- **Observed problem:** As shown by Section 1's **STOP** boundary and Section 2's raw JSON output, the RAG flow ends immediately after `POST /api/v1/search`; no endpoint accepts a meeting transcript and returns a structured, citation-backed software estimate.
- **Probable cause:** `api/search_router.py` exposes only low-level chunk retrieval, leaving Layer 3 without an end-to-end transcript estimation entry point or a grounded LLM generation stage connected to `foundation/llm/`.
- **Proposed solution:** Add a **Transcript Estimation Endpoint** to orchestrate the full RAG flow for Layer 2 and Layer 1 clients and an **Estimate Generator** stage that synthesizes a grounded, component-level estimate referencing the retrieved historical budgets and explicitly flagging uncovered requirements.

### Others

- **Aggregate-Only Retrieval Telemetry:** `POST /api/v1/search` returns only a single `search_time_ms` integer (`344 ms` vector / `578 ms` hybrid), collapsing embedding and database latencies and omitting the lexical FTS match count (the `0`-hit FTS collapse was only discoverable by back-calculating `1/(60+rank)` from the RRF scores).

---

## 4. Architectural Evolution Proposal

> **Scope Note**: As in Section 1, this diagram covers the RAG pipeline exclusively; static CAG-only components (`backend/streamlit_app.py`, `api/estimations_router.py`, `api/sessions_router.py`, `generation/cag/`, `generation/conversation/`, `generation/agentic/`, and static CAG `domain/` routes) remain out of scope.

```mermaid
flowchart TB
    subgraph L1["Layer 1 — Clients"]
        FE["frontend/ (Planned — not implemented for RAG)"]
        CLI["CLI & HTTP Clients\n(query_examples.py, eval_hybrid_search.py,\ntrace_transcript.py, curl)"]
    end

    subgraph L2["Layer 2 — Business Backend"]
        BIZ["External Business Backend\n(Unimplemented boundary — absent in monorepo)"]
    end

    subgraph L3["Layer 3 — AI Service (backend/src/aie_estimator/ — RAG Scope)"]
        subgraph API["HTTP Routers (server.py)"]
            R_ING["api/ingestion_router.py\nPOST /api/v1/ingestion/runs\nGET /api/v1/ingestion/jobs/{job_id}"]
            R_EMB["api/embeddings_router.py\nPOST /api/v1/embeddings/ingest"]
            R_SRC["api/search_router.py\nPOST /api/v1/search (vector | hybrid)"]
            R_EST["[NEW] Transcript Estimation Endpoint"]:::new
        end

        subgraph ING["Offline Ingestion (ingestion/)"]
            ORCH["orchestrator.py\n(catalog/, loaders/, parsers/,\ncleaning/, pii/, normalizers/)"]
        end

        subgraph RAG["RAG Core (generation/rag/)"]
            RAG_ING["ingestor.py\nRagIngestor.ingest"]
            CHUNK["chunking/\nJSONStructuralChunker\n(+ offline strategies)"]
            EMB["embedding/embedder.py\nOpenAIEmbedder\n(embed_one / embed_many)"]
            PRE["[NEW] Transcript Pre-Processor &\nExtract Metadata-Filter"]:::new
            RET["retriever.py\nSemanticRetriever.search"]
            SEL["[NEW] Result Filter & Selector"]:::new
            ENR["[NEW] Context Enrichment"]:::new
            GEN["[NEW] Estimate Generator"]:::new
        end

        subgraph PERS["Persistence (foundation/persistence/)"]
            POOL["database.py + migrate.py\n(AsyncConnectionPool, 0001..0007)"]
            REPOS_ING["repositories/\njobs.py, mappings.py, quarantine.py"]
            REPO_VEC["repositories/vector_store.py\nVectorStoreRepository\n(cosine distance + RRF hybrid)"]
        end
    end

    OAI["OpenAI Embeddings API\n(text-embedding-3-small, 1536 dims)"]
    LLM["LLM Provider API\n(via existing foundation/llm/)"]
    PG[("PostgreSQL 17 + pgvector\npublic.documents, public.chunks\n(halfvec HNSW, metadata GIN,\nEnglish FTS GIN, pg_stat_statements)")]

    FE -. "planned" .-> BIZ
    BIZ -. "planned" .-> R_EST
    CLI -- "JSON / HTTP" --> R_ING
    CLI -- "HistoricalBudget JSON" --> R_EMB
    CLI -- "Direct query" --> R_SRC
    CLI -- "Raw transcript" --> R_EST

    R_ING --> ORCH
    ORCH --> REPOS_ING
    REPOS_ING --> POOL

    R_EMB --> RAG_ING
    RAG_ING -- "I1. split\nbudget" --> CHUNK
    RAG_ING -- "I2. embed\nmany" --> EMB
    RAG_ING -- "I3. persist\ndoc & chunks" --> REPO_VEC

    R_SRC --> RET
    RET -- "R1. embed\none" --> EMB
    RET -- "R2. cosine or\nRRF query" --> REPO_VEC

    R_EST -- "E1. raw\ntranscript" --> PRE
    PRE -- "E2. sub-queries +\nSearchFilters" --> RET
    RET -- "E3. candidate\nchunks" --> SEL
    SEL -- "E4. filtered &\ndiverse chunks" --> ENR
    ENR -- "E5. parent budget\nmetadata" --> REPO_VEC
    ENR -- "E6. enriched evidence\n+ gap flags" --> GEN
    GEN -- "HTTPS" --> LLM
    GEN -- "E7. estimation" --> R_EST

    EMB -- "HTTPS" --> OAI
    REPO_VEC --> POOL
    POOL --> PG

    classDef new fill:#e6fffa,stroke:#2c7a7b,stroke-width:2px,color:#234e52
    style BIZ fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 5 5,color:#4a5568
    style FE fill:#f7fafc,stroke:#a0aec0,stroke-dasharray: 5 5,color:#4a5568
```

The **Transcript Estimation Endpoint** accepts a raw transcript and orchestrates four new stages into a structured estimate: **Transcript Pre-Processor & Extract Metadata-Filter** removes noise and emits per-capability sub-queries plus `SearchFilters` to `SemanticRetriever`; **Result Filter & Selector** prunes weak candidates, caps per-budget dominance, and merges hits; **Context Enrichment** attaches parent-budget totals, `document_id`/`chunk_id`/`source_path` provenance, and unsupported requirements (loyalty points); and **Estimate Generator** calls `foundation/llm/` to synthesize a traceable estimate. **Transcript Pre-Processor & Extract Metadata-Filter** is the single most critical piece first: embedding the `822`-token transcript compressed distances to `0.5281`–`0.5751`, collapsed FTS to `0` hits (`delta = 0`), and missed dashboard and `BUD-2024-017` MVP chunks no later stage can recover.
