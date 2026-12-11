# BitLens System Architecture

BitLens decouples **offline visual page indexing** from **low-latency online retrieval and synthesis**, avoiding brittle OCR pipelines while keeping multi-vector RAM usage 32x smaller than unquantized ColPali/ColQwen deployments.

---

## 1. End-to-End Full-Stack Dataflow

![BitLens System Architecture](../Bitlens.png?v=2)

```mermaid
flowchart LR
    subgraph Entry["1. User & RBAC Entry"]
        UI["Editorial Web UI<br/>(static/index.html)"] -->|"X-Role: finance | legal | executive"| Auth["RBAC Middleware<br/>(src/main.py)"]
        UI -->|"POST /api/upload (202 Accepted)"| Auth
    end

    subgraph Ingest["2. Offline Async Ingestion"]
        Auth -->|"BackgroundTasks + Job Registry"| Render["PDF Rasterizer<br/>(150 DPI JPEG)"]
        Render -->|"24-Page RPC Chunks"| Modal1["Modal GPU Worker<br/>(ColQwen2.5 3B)"]
    end

    subgraph Persist["3. Neon / R2 / Qdrant Persistence"]
        Render -->|"JPEG Bytes"| R2[("Cloudflare R2<br/>Page Images")]
        Modal1 -->|"1-Bit RAM + FP32 Disk"| Qdrant[("Qdrant Vector DB<br/>MAX_SIM + ACLs")]
        Render -.->|"Doc & Tenant Metadata"| Neon[("Neon / Payload<br/>Document Registry")]
    end

    subgraph Online["4. RBAC + Cache + Retriever + Gemini VLM"]
        Auth -->|"GET / POST /api/query"| Cache{"QueryCache<br/>(LRU + 1h TTL)"}
        Cache -->|"HIT (<10ms)"| Output
        Cache -->|"MISS"| Modal2["Modal GPU<br/>Query Tokens"]
        Modal2 --> Search["Qdrant MAX_SIM Search<br/>(ACL Filter + 8x Rescore)"]
        Qdrant -.-> Search
        Search --> Expand["Neighbor Expansion<br/>[N, N+1, N-1]"]
        Expand --> Fetch["Fetch Page Images"]
        R2 -.-> Fetch
        Fetch --> VLM["Gemini 3.5 Flash Lite<br/>(High-Res Vision)"]
        VLM -->|"Store in Cache"| Cache
    end

    subgraph Output["5. Split-Screen UI Output"]
        VLM --> Synth["Left Pane: Grounded Answer<br/>+ Clickable [Page X] Pills"]
        Fetch --> Insp["Right Pane: Visual Inspector<br/>+ /api/pages/{doc_id}/{page}"]
    end
```

---

## 2. Online Request Sequence

```mermaid
sequenceDiagram
    actor User
    participant UI as Editorial Web UI (static/index.html)
    participant API as FastAPI + RBAC (src/main.py)
    participant Cache as QueryCache (src/cache.py)
    participant Enc as UnifiedColQwenEncoder (src/encoder.py)
    participant Modal as Modal GPU (src/modal_encoder.py)
    participant Qdrant as Qdrant Cloud (src/vector_store.py)
    participant R2 as Cloudflare R2 (src/storage.py)
    participant Gemini as Gemini 3.5 Flash Lite (src/generator.py)

    User->>UI: Select Role (Finance/Legal/Executive) & Ask Query
    UI->>API: POST /api/query (X-Role, query, doc_id)
    API->>Cache: get(role, dept_id, doc_id, normalized_query)
    alt Cache Hit (<10ms)
        Cache-->>API: Cached JSON response
        API-->>UI: 200 OK (cache_hit: true)
    else Cache Miss
        API->>Enc: encode_query(query)
        Enc->>Modal: encode_queries.remote([query])
        Modal-->>Enc: query_multivector [num_tokens, 128] (FP32)
        API->>Qdrant: query_points(MAX_SIM, filter=allowed_depts, oversampling=8.0, rescore=True)
        Qdrant-->>API: Top-K seed hits (doc_id, page_num, score)
        Note over API: Expand neighbors [N, N+1, N-1] & sort in reading order
        API->>R2: Fetch page JPEGs
        R2-->>API: Page images (RGB)
        API->>Gemini: generate_content(interleaved [Page X] + JPEGs, MEDIA_RESOLUTION_HIGH)
        Gemini-->>API: Grounded answer + [Page X] tags
        API->>Cache: set(..., response)
        API-->>UI: 200 OK (cache_hit: false, telemetry)
    end
```

---

## 3. Module-by-Module Code Pointers

| Module | Responsibility | Key Implementation Details |
| --- | --- | --- |
| `src/main.py` | FastAPI app & RBAC | Enforces `X-Role` (`finance`, `legal`, `executive`), serves `static/index.html`, handles non-blocking `202 Accepted` PDF uploads with `BackgroundTasks`, exposes `GET /api/jobs/{job_id}`, `GET /api/documents`, `POST /api/query`, and `GET /api/pages/{doc_id}/{page_num}`. |
| `src/cache.py` | Thread-safe query cache | `QueryCache` (LRU + 1-hour TTL) keyed by `(role, department_id, doc_id, normalized_query)` with `threading.RLock`, `stats()`, and automatic invalidation on new document indexing. |
| `src/modal_encoder.py` | Serverless GPU inference | Runs `vidore/colqwen2.5-v0.2` on `["L4", "A10G", "L40S", "T4"]` with `enable_memory_snapshot=True`, persistent Hugging Face volume cache, `bfloat16`/`float16` precision, and `attention_mask` padding stripping. |
| `src/encoder.py` | Encoder client & fallback | Serializes `PIL.Image` pages into JPEG bytes in `24`-page RPC chunks (`batch_size=8`) and automatically falls back to local Apple Silicon `MPS` or `CPU` if Modal is unreachable. |
| `src/vector_store.py` | Multi-vector DB & quantization | Configures Qdrant with `MultiVectorComparator.MAX_SIM`, `hnsw_config(m=0)`, `on_disk=True` (`FP32`), `BinaryQuantization(always_ram=True)`, `UUID5` idempotent upserts, and pre-filtered `department_id` ACLs. |
| `src/retriever.py` | Retrieval & table expansion | Keys candidates by `(doc_id, page_num)` to prevent cross-document collisions, prioritizes `(p_num + 1, p_num - 1)` for forward-spilling tables, and sorts pages in ascending order. |
| `src/generator.py` | Grounded VLM synthesis | Interleaves explicit `--- Document \| Page X ---` headers and RGB images, sends `MEDIA_RESOLUTION_HIGH` + `thinking_budget=1024` to Gemini 3.5 Flash Lite, and extracts `[Page X]` citations. |
| `src/judge.py` | VLM-as-a-Judge auditor | Performs deterministic `[Page X]` bounds checks + zero-temp JSON rubric scoring (`visual_faithfulness`, `citation_precision`, `answer_correctness`, `PASS`/`FAIL`) against retrieved page screenshots. |
| `static/index.html` | Editorial split-screen UI | Swiss-precision editorial interface (`Instrument Serif`, `Inter`, `JetBrains Mono`) with RBAC role switcher, live 3-step upload progress bar, clickable `[Page X]` citation pills, and interactive page evidence inspector. |

---

## 4. Key Engineering Tradeoffs

1. **Asymmetric Quantization (`FP32` Query vs. `1-Bit` Document) + `8.0x` Rescoring:**
   - Quantizing both query and document vectors to 1-bit degrades fine-grained numerical table matching. Keeping queries in `float32`, scanning 1-bit document vectors in RAM, and rescoring the top `8.0x` candidates against `float32` vectors on disk preserves **>99.9% of FP32 NDCG@5** while shrinking index RAM by **32.0x** (`1.08 GB` $\rightarrow$ `33.9 MB` on 2,942 pages).

2. **Disabling HNSW (`m=0`) for Multi-Vector Collections:**
   - Building an HNSW graph over ~768 vectors per page inflates ingestion time and RAM. With 1-bit binary vectors pinned in RAM (`~12 KB/page`), Qdrant's SIMD bitwise scan evaluates tens of thousands of pages in single-digit milliseconds without HNSW overhead.

3. **Neighbor Expansion Capped at 4 Pages (`max_expanded_pages=4`):**
   - Expanding seed hits to `[N, N+1, N-1]` captures split financial tables (`+5.8%` Recall@5 on ViDoRe V3), while capping total images at 4 prevents VLM context dilution and keeps end-to-end latency tight.

---

## 5. VLM-as-a-Judge Evaluation Architecture

```mermaid
flowchart LR
    Inputs["Query + Retrieved Page JPEGs<br/>+ Generated Answer + Reference (Opt.)"] --> Bounds["Deterministic Citation Check<br/>([Page X] in retrieved_pages)"]
    Inputs --> Judge["VLMJudge (src/judge.py)<br/>Gemini 3.5 Flash Lite (temp=0.0, JSON)"]
    Bounds --> Gate{"Audit Gate<br/>(All Scores >= 4 & Valid Citations)"}
    Judge --> Gate
    Gate --> Report["Verdict: PASS / FAIL<br/>visual_faithfulness • citation_precision<br/>answer_correctness • rationale"]
```

Run offline on FinanceBench or live against Qdrant Cloud via `benchmarks/eval_llm_judge.py`.

---

## 6. References

- **ColPali: Efficient Document Retrieval with Vision Language Models** — Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo (*ICLR 2025*, [arXiv:2407.01449](https://arxiv.org/abs/2407.01449)).
