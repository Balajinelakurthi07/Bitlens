# Master Implementation Plan: Visually Grounded Financial RAG (`ColQwen2.5` + `Qdrant` + `Gemini`)

## System Goal & Architecture Shift

Build an end-to-end, OCR-free Multimodal RAG system for company earnings reports and financial filings.

* **No LangChain / LangGraph:** Use direct, typed Python modules for minimal latency and full control over multi-vector PyTorch tensors.
* **Core Stack:** `colpali-engine` (`vidore/colqwen2.5-v0.2`), `pypdfium2`, `qdrant-client` (with `MAX_SIM` + Binary Quantization), Cloudflare R2 (`boto3` S3-compatible client) for page image persistence, `google-genai` (Gemini 2.5 Flash / 3 Flash) for grounded visual synthesis, and `gradio` (with Hugging Face `@spaces.GPU` support) for the public UI.

---

## Architecture Evolution: Strategy 1 vs. Strategy 2

```mermaid
flowchart TD
    subgraph Strategy_1["Strategy 1 (Archived): Text-Centric Hybrid Pipeline"]
        PDF1[Financial PDF] --> OCR[OCR / Docling Layout Detection]
        OCR -->|Lossy Text Decomposition| TXT[Text Tokens]
        OCR -->|Fragile Table Grid| TBL[Markdown Tables]
        OCR -->|Misses Vector Charts| IMG[Picture Crops]
        TXT & TBL & IMG --> EMB1[Dense Embeddings + BM25 Sparse Index]
        EMB1 --> PG[PostgreSQL pgvector + tsvector]
        PG --> RERANK[Cross-Encoder Reranker]
        RERANK --> LLM1[Text LLM + Visual Fallback]
    end

    subgraph Strategy_2["Strategy 2 (New): Pure Vision-First Late Interaction RAG"]
        PDF2[Financial PDF] --> RAST[pypdfium2 Rasterizer<br/>150 DPI JPEG Compression]
        RAST -->|Full Page Image| CQ[ColQwen2.5 Vision Encoder<br/>vidore/colqwen2.5-v0.2]
        RAST -->|Persist Image| R2[Cloudflare R2 Bucket]
        CQ -->|Multi-Vector Patch Embeddings| QD[Qdrant Collection<br/>MAX_SIM + Binary Quantization]
        
        Q[User Query] --> CQ_TXT[ColQwen2.5 Query Tokenizer]
        CQ_TXT -->|Query Multi-Vectors| QD
        QD -->|Top-2 Pages| EXP[Neighbor-Page Expansion<br/>N-1, N, N+1 max 4 pages]
        EXP -->|Fetch Page JPEGs| R2
        EXP --> GEMINI[Gemini 2.5 Flash Multimodal VLM]
        GEMINI --> ANSWER[Visually Grounded Answer + Inline Page Citations]
    end
```

---

## Directory Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── config.py          # Typed settings (QDRANT_URL, QDRANT_API_KEY, GEMINI_API_KEY, R2_*)
│   ├── pdf_processor.py   # pypdfium2 rasterization (150-200 DPI, max 1280px, JPEG quality 85)
│   ├── encoder.py         # ColQwen2.5 wrapper (batch image encoding + query encoding)
│   ├── vector_store.py    # Qdrant collection setup (MAX_SIM + Binary Quantization) & search
│   ├── storage.py         # Cloudflare R2 upload / presigned URL fetcher with local fallback
│   ├── retriever.py       # Top-K retrieval + Neighbor-Page Expansion [N-1, N, N+1]
│   └── generator.py       # Gemini multimodal prompt & citation synthesis ([Page X])
├── benchmarks/
│   ├── eval_tatdqa.py     # Benchmark retrieval against Hugging Face vidore/tatdqa_test
│   └── results.json       # Output metrics (NDCG@5, Recall@1, Recall@3, Latency, Compression)
├── app.py                 # Gradio UI (Live PDF Upload + Chat + Cited Page Viewer)
├── requirements.txt       # Direct pinned dependencies
├── .env.example           # Documented environment variables
├── README.md              # Documentation with benchmark metrics & deployment guide
└── plans/
    └── strategy_1_docling_hybrid_rag.md # Archived Strategy 1 documentation
```

---

## Sequential Implementation Stages

### Stage 1: Ingestion & Querying (Working Core Engine)

Goal: Deliver a functional, tested pipeline that ingests a financial PDF, indexes it in Qdrant with `MAX_SIM` + Binary Quantization, and answers queries with visual citations via Gemini 2.5 Flash.

1. **Environment & Dependency Setup (`requirements.txt`, `src/config.py`)**:
   - Clean, lightweight dependencies: `colpali-engine>=0.3.0`, `torch>=2.2.0`, `transformers>=4.45.0`, `pypdfium2>=4.30.0`, `qdrant-client>=1.11.0`, `google-genai>=0.1.0`, `boto3>=1.34.0`, `Pillow>=10.0.0`, `pydantic-settings>=2.2.0`, `gradio>=4.20.0`.
   - Settings validation in `src/config.py` with automatic fallback to local storage if R2 is unconfigured.

2. **PDF Rasterization (`src/pdf_processor.py`)**:
   - Use `pypdfium2` to render pages at `scale=2.0` (~144–150 DPI).
   - Constrain longest edge to `1280px` and compress to JPEG (`quality=85`) to retain crisp footnote / table line clarity while minimizing storage size.
   - Return structured dicts: `[{"doc_id": str, "page_num": int, "image": PIL.Image, "bytes": bytes}]`.

3. **ColQwen2.5 Multi-Vector Encoder (`src/encoder.py`)**:
   - Load `vidore/colqwen2.5-v0.2` via `ColQwen2_5` and `ColQwen2_5_Processor` from `colpali_engine.models`.
   - Device auto-selection: `cuda` -> `mps` -> `cpu`. Precision: `torch.bfloat16` on GPU/Apple Silicon MPS, `torch.float32` on CPU.
   - Methods:
     - `encode_images(images: list[Image], batch_size: int = 2) -> list[list[list[float]]]`: Generates ~`768 x 128` patch vectors per page.
     - `encode_query(query: str) -> list[list[float]]`: Encodes query text into ~`15 x 128` token vectors.

4. **Qdrant Multi-Vector Storage with Binary Quantization (`src/vector_store.py`)**:
   - Configure late-interaction collection:
     ```python
     from qdrant_client import QdrantClient, models

     client.create_collection(
         collection_name=collection_name,
         vectors_config={
             "colqwen": models.VectorParams(
                 size=128,
                 distance=models.Distance.COSINE,
                 multivector_config=models.MultiVectorConfig(
                     comparator=models.MultiVectorComparator.MAX_SIM
                 ),
                 hnsw_config=models.HnswConfigDiff(m=0),
                 on_disk=True,
             )
         },
         quantization_config=models.BinaryQuantization(
             binary=models.BinaryQuantizationConfig(always_ram=True)
         ),
     )
     ```
   - Store payload metadata: `{"doc_id": str, "doc_name": str, "page_num": int, "total_pages": int, "image_url": str}`.
   - Search with rescore and oversampling:
     ```python
     client.query_points(
         collection_name=collection_name,
         using="colqwen",
         query=query_multivector,
         limit=top_k,
         search_params=models.SearchParams(
             quantization=models.QuantizationSearchParams(
                 rescore=True,
                 oversampling=2.0
             )
         )
     )
     ```

5. **Cloudflare R2 Storage (`src/storage.py`)**:
   - Upload page JPEG binaries to Cloudflare R2 bucket with key `financial-reports/{doc_id}/page_{page_num}.jpg`.
   - Return publicly accessible URL or presigned GET URL; fall back to local disk (`storage/pages/`) if credentials are not provided.

6. **Neighbor-Page Expansion & Grounded Generator (`src/retriever.py`, `src/generator.py`)**:
   - **Multi-Page Table Mitigation**: For the top retrieved pages `page_num = N`, automatically append adjacent pages `[N-1, N, N+1]` bounded by `1` and `total_pages`. Deduplicate up to a maximum of 4 pages.
   - **Gemini Synthesis**: Feed retrieved page images + user question to `gemini-2.5-flash` using `google-genai`. Prompt enforces strict factual grounding, reading numbers directly from charts/tables, and citing `[Page X]`.

7. **Verification Gate (Stage 1 Done)**:
   - Run end-to-end test on `tesla.pdf` to confirm:
     - All 33 pages rasterize cleanly in ~2 seconds.
     - Encoding produces `[num_patches, 128]` tensors.
     - Querying "What are the cumulative unsupervised robotaxi miles?" retrieves Page 8 with top score.
     - Gemini outputs grounded answer citing `[Page 8]`.

---

### Stage 2: Testing & Benchmarking (`ViDoRe / TAT-DQA`)

Goal: Validate model accuracy, compression efficiency, and latency against public financial benchmark datasets.

1. **Unit & Pipeline Tests (`tests/`)**:
   - `test_pdf_processor.py`: Verify resolution, aspect ratio preservation, and JPEG size limit (< 250KB per page).
   - `test_encoder.py`: Verify tensor dimension `(N, 128)` and norm.
   - `test_vector_store.py`: Test Qdrant upsert and `MAX_SIM` retrieval idempotency.
   - `test_retriever_expansion.py`: Verify `[N-1, N, N+1]` boundary conditions (page 1 has no page 0, page max has no max+1).

2. **Benchmark Execution (`benchmarks/eval_tatdqa.py`)**:
   - Dataset: `vidore/tatdqa_test` via Hugging Face `datasets` (financial document QA with complex tables and reasoning).
   - Comparison Protocol:
     - **Run A (Unquantized BF16 Baseline)**: Measure `NDCG@5`, `Recall@1`, `Recall@3`, `MRR@5`, query latency (ms), and RAM (MB).
     - **Run B (Binary Quantized + Rescoring)**: Measure the exact same metrics on the same dataset.
   - Validation Target: Confirm `< 2%` NDCG degradation with `~32x` index memory reduction.
   - Results Output: Serialized to `benchmarks/results.json` and rendered as a Markdown summary table for `README.md`.

---

### Stage 3: Deployment & Live Results

Goal: Deliver a public-facing, zero-idle-cost visual RAG web application and documentation.

1. **Interactive Gradio Application (`app.py`)**:
   - Two-column layout:
     - **Left Column**: PDF upload drag-and-drop + dropdown with sample pre-indexed financial reports (e.g., Tesla 2026 Q3, Apple 10-K) for immediate zero-wait testing.
     - **Right Column**: Multimodal chat interface + **Cited Page Gallery** (displays side-by-side high-res screenshots of the cited pages with bounding highlights).
   - Ingestion progress bar: `Rasterizing PDF -> Encoding visual patches -> Upserting to Qdrant`.

2. **Hugging Face ZeroGPU Optimization (`@spaces.GPU`)**:
   - Decorate batch PDF indexing with `@spaces.GPU(duration=45)` so GPU hardware attaches only during active upload/indexing and releases immediately after.
   - Keep query text encoding fast on CPU (or `@spaces.GPU(duration=5)`).

3. **Cloud Infrastructure Setup (Zero-Idle-Cost)**:
   - **Vector Database**: Qdrant Cloud Free Tier (1 GB RAM cluster holding ~8,000–10,000 binary-quantized pages).
   - **Asset Storage**: Cloudflare R2 Free Tier (10 GB storage with 0 egress costs).
   - **LLM Synthesis**: Gemini API (`gemini-2.5-flash`).
   - **Secrets Management**: Documented `.env.example` and Space secrets for `QDRANT_URL`, `QDRANT_API_KEY`, `GEMINI_API_KEY`, `R2_ENDPOINT_URL`, `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`.

4. **Documentation (`README.md`)**:
   - Architecture diagram, benchmark comparison table, local setup instructions, and live Hugging Face Space demo link.
