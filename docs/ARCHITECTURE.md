# BitLens System Architecture

BitLens decouples **offline visual page indexing** from **low-latency online retrieval and synthesis**, avoiding brittle OCR pipelines while keeping multi-vector RAM usage 32x smaller than unquantized ColPali/ColQwen deployments.

---

## 1. End-to-End Dataflow

```mermaid
flowchart LR
    subgraph Offline["1. Offline Ingestion (Async)"]
        PDF["Financial PDF"] --> Render["Page Renderer<br/>(150–200 DPI JPEG)"]
        Render --> R2[("Cloudflare R2<br/>Page Images")]
        Render --> Modal1["Modal GPU Worker<br/>(ColQwen2.5 3B)"]
        Modal1 --> Qdrant[("Qdrant Vector DB<br/>1-Bit RAM + FP32 Disk")]
        Render --> Neon[("Neon Postgres<br/>Doc & Tenant Metadata")]
    end

    subgraph Online["2. Online Query Path (<100ms Search)"]
        User["User Query + Dept ID"] --> Modal2["Modal GPU<br/>Query Tokens"]
        Modal2 --> Search["Qdrant MAX_SIM Search<br/>(8x Oversample + Rescore)"]
        Qdrant -.-> Search
        Search --> Expand["Neighbor Expansion<br/>[N, N+1, N-1]"]
        Expand --> Fetch["Fetch Page Images"]
        R2 -.-> Fetch
        Fetch --> VLM["Gemini 2.5 Flash<br/>(High-Res Vision)"]
        VLM --> Out["Grounded Answer<br/>+ [Page X] Citations"]
    end
```

---

## 2. Online Request Sequence

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI (app/main.py)
    participant Enc as UnifiedColQwenEncoder (src/encoder.py)
    participant Modal as Modal GPU (src/modal_encoder.py)
    participant Qdrant as Qdrant Cloud (src/vector_store.py)
    participant R2 as Cloudflare R2 (src/storage.py)
    participant Gemini as Gemini 2.5 Flash (src/generator.py)

    User->>API: POST /api/query (query, department_id)
    API->>Enc: encode_query(query)
    Enc->>Modal: encode_queries.remote([query])
    Modal-->>Enc: query_multivector [num_tokens, 128] (FP32)
    API->>Qdrant: query_points(MAX_SIM, filter=dept_id, oversampling=8.0, rescore=True)
    Qdrant-->>API: Top-K seed hits (doc_id, page_num, score)
    Note over API: Expand neighbors [N, N+1, N-1] & sort in reading order
    API->>R2: Parallel fetch page JPEGs
    R2-->>API: Page images (RGB)
    API->>Gemini: generate_content(interleaved [Page X] + JPEGs, MEDIA_RESOLUTION_HIGH)
    Gemini-->>API: Grounded answer + [Page X] tags
    API-->>User: JSON response (answer, cited_pages, page_urls)
```

---

## 3. Module-by-Module Code Pointers

| Module | Responsibility | Key Implementation Details |
| --- | --- | --- |
| `src/modal_encoder.py` | Serverless GPU inference | Runs `vidore/colqwen2.5-v0.2` on `["L4", "A10G", "L40S", "T4"]` with `enable_memory_snapshot=True`, persistent Hugging Face volume cache, `bfloat16`/`float16` precision, and `attention_mask` padding stripping. |
| `src/encoder.py` | Encoder client & fallback | Serializes `PIL.Image` pages into JPEG bytes in `24`-page RPC chunks (`batch_size=8`) and automatically falls back to local Apple Silicon `MPS` or `CPU` if Modal is unreachable. |
| `src/vector_store.py` | Multi-vector DB & quantization | Configures Qdrant with `MultiVectorComparator.MAX_SIM`, `hnsw_config(m=0)`, `on_disk=True` (`FP32`), `BinaryQuantization(always_ram=True)`, `UUID5` idempotent upserts, and pre-filtered `department_id` ACLs. |
| `src/retriever.py` | Retrieval & table expansion | Keys candidates by `(doc_id, page_num)` to prevent cross-document collisions, prioritizes `(p_num + 1, p_num - 1)` for forward-spilling tables, and sorts pages in ascending order. |
| `src/generator.py` | Grounded VLM synthesis | Interleaves explicit `--- Document \| Page X ---` headers and RGB images, sends `MEDIA_RESOLUTION_HIGH` + `thinking_budget=1024` to Gemini 2.5 Flash, and extracts `[Page X]` citations. |

---

## 4. Key Engineering Tradeoffs

1. **Asymmetric Quantization (`FP32` Query vs. `1-Bit` Document) + `8.0x` Rescoring:**
   - Quantizing both query and document vectors to 1-bit degrades fine-grained numerical table matching. Keeping queries in `float32`, scanning 1-bit document vectors in RAM, and rescoring the top `8.0x` candidates against `float32` vectors on disk preserves **>99.9% of FP32 NDCG@5** while shrinking index RAM by **32.0x** (`1.08 GB` $\rightarrow$ `33.9 MB` on 2,942 pages).

2. **Disabling HNSW (`m=0`) for Multi-Vector Collections:**
   - Building an HNSW graph over ~768 vectors per page inflates ingestion time and RAM. With 1-bit binary vectors pinned in RAM (`~12 KB/page`), Qdrant's SIMD bitwise scan evaluates tens of thousands of pages in single-digit milliseconds without HNSW overhead.

3. **Neighbor Expansion Capped at 4 Pages (`max_expanded_pages=4`):**
   - Expanding seed hits to `[N, N+1, N-1]` captures split financial tables (`+5.8%` Recall@5 on ViDoRe V3), while capping total images at 4 prevents VLM context dilution and keeps end-to-end latency tight.
