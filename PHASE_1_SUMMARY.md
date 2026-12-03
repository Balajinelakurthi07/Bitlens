# Phase 1 Summary: Visually Grounded Financial RAG Engine

## 1. Executive Summary

Phase 1 established the core ingestion, multi-vector indexing, retrieval, and multimodal generation pipeline for financial documents (10-K, 10-Q, earnings presentations). By transitioning from traditional OCR/layout parsers (Strategy 1) to **Late Interaction Visual Document Retrieval (ColQwen2 + Qdrant + Gemini)**, we eliminated document parsing fragility, recovered previously dropped vector charts, and achieved end-to-end grounded generation with inline page citations.

---

## 2. Deliverables Completed

### A. Core Engine (`src/`)

| Module | Implementation | Verification Status |
| :--- | :--- | :--- |
| **`src/config.py`** | Typed Pydantic Settings reading `.env` for Qdrant, Cloudflare R2, Gemini API keys, and model parameters. | ✅ Verified |
| **`src/pdf_processor.py`** | `pypdfium2` rasterizer rendering at ~150 DPI (`scale=2.0`), longest edge capped at `1280px`, compressed to optimized JPEG (`quality=85`). | ✅ Verified (33 pages in < 3s, ~120KB/page) |
| **`src/storage.py`** | Cloudflare R2 image persistence via `boto3` (`s3://productionrag/financial-reports/...`) with automatic local disk fallback. | ✅ Verified (R2 upload & fetch round-trip) |
| **`src/encoder.py`** | ColQwen multi-vector patch encoder running on Apple Silicon GPU (`mps`, `torch.bfloat16`). Produces 731 patch vectors (dim: 128) per page. | ✅ Verified |
| **`src/vector_store.py`** | Qdrant multi-vector store configured with Late Interaction (`MAX_SIM`), `BinaryQuantization(always_ram=True)`, and `on_disk=True`. Supports multi-tenant department filtering via `MatchAny`. | ✅ Verified (Embedded disk & remote cloud modes) |
| **`src/retriever.py`** | Query multi-vector search with **Neighbor-Page Expansion** ($[N-1, N, N+1]$ bounded by 1 and `total_pages`, capped at max 4 pages). | ✅ Verified (Page 8 retrieved as #1 top hit) |
| **`src/generator.py`** | Gemini Multimodal VLM grounding (`gemini-3.5-flash-lite`) enforcing exact numerical fidelity from charts and mandatory citations `[Page X]`. | ✅ Verified |
| **`src/pipeline.py`** | Unified high-level API: `index_pdf()`, `index_pdf_bytes()`, and `query()`. | ✅ Verified |

### B. FastAPI Endpoint Integration

The Visual RAG pipeline is connected directly into the existing multi-tenant FastAPI application:
1. **Document Upload (`POST /api/v1/documents/upload`)**:
   - Authenticates the user and enforces Zero-Trust department access control.
   - Computes SHA-256 for idempotent deduplication.
   - Saves document metadata in PostgreSQL and raw binaries in Cloudflare R2.
   - Automatically invokes `visual_pipeline.index_pdf_bytes()` to rasterize, encode with ColQwen2, and index multi-vectors into Qdrant tagged with `department_id`.
2. **Grounded Query (`POST /api/v1/chat/query`)**:
   - Enforces user department authorization.
   - Queries Qdrant with `department_id` filtering.
   - Passes retrieved page screenshots directly to Gemini.
   - Returns grounded answer with citations containing page numbers, visual similarity scores, and image URLs.
   - Automatically falls back to legacy text retrieval if the requested document only exists in the legacy text index.

### C. End-to-End Verification (`verify_phase1.py`)

Executed full pipeline on Tesla's Q3 financial filing (`tesla.pdf`):
* **Query**: *"What are the cumulative unsupervised robotaxi miles and operating hours in Austin?"*
* **Top Retrieved Hit**: **Page 8 (Score: 21.56)**
* **Expanded Context**: Page 7, Page 8, Page 9
* **Gemini Output**:
  > *"As of the end of the quarter, there were nearly two million cumulative unsupervised miles for the Robotaxi service [Page 8]. The chart titled 'Cumulative Unsupervised Robotaxi Miles' shows a sharp upward trend starting from January 2026 (near 0) up to September 2026, reaching approximately 2,000,000 miles [Page 8]. Operating hours for Robotaxi in Austin are from 6 am to midnight [Page 8]."*
* **Status**: **100% Passed**.

---

## 3. Libraries & Dependencies Installed

| Library | Version / Source | Purpose |
| :--- | :--- | :--- |
| **`colpali-engine`** | `0.3.8` | ColPali / ColQwen multi-vector vision-language retrieval architecture. |
| **`qdrant-client`** | `1.13.2` | Multi-vector vector database with native `MAX_SIM` Late Interaction and Binary Quantization. |
| **`pypdfium2`** | `4.30.1` | High-speed PDF rasterization to PIL Images without system poppler dependencies. |
| **`google-genai`** | `1.65.0` | Official Google GenAI SDK for Gemini Multimodal visual synthesis. |
| **`torch`** | `2.15.0` | PyTorch backend with Apple Silicon GPU acceleration (`mps`). |
| **`transformers`** | `4.47.1` | Hugging Face model loading and tokenizer runtime. |
| **`boto3`** | `1.37.9` | S3-compatible client for Cloudflare R2 page JPEG uploads. |
| **`greenlet`** | `3.5.6` | Async concurrency shim required by SQLAlchemy async engine in FastAPI. |
| **`pydantic-settings`** | `2.8.1` | Type-safe environment configuration loading from `.env`. |

---

## 4. Bottlenecks Solved

### #1. Vector-Drawn Charts Decomposed into Orphan Text
* **The Problem**: In Docling (Strategy 1), charts drawn via vector stroke commands (like the Robotaxi bar chart on Page 8) were decomposed into disconnected text tokens (`2,000,000`, `Jan-2026`, `Feb-2026`). Docling's layout model failed to wrap them in a `PictureItem`, dropping the visual graphic entirely.
* **The Solution**: ColQwen2 operates on raw page image patches. Every visual element—lines, bars, shading, footnotes—is embedded directly into 731 multi-vectors. The search query directly aligned with the visual patches of the blue Robotaxi bar chart, ranking Page 8 at #1.

### #2. ColQwen2.5 vs ColQwen2 Checkpoint Architecture Mismatch
* **The Problem**: Attempting to load `vidore/colqwen2.5-v0.2` inside `colpali-engine` caused a state-dict shape mismatch:
  `size mismatch for visual.merger.mlp.2.weight: copying a param with shape [2048, 5120] from checkpoint, the shape in current model is [1280, 5120]`. This occurred because `colpali-engine`'s `ColQwen2` wrapper inherits from `Qwen2VL` (1280 hidden units), whereas Qwen2.5-VL uses 2048 units.
* **The Solution**: Pointed to the production gold-standard `vidore/colqwen2-v1.0` (based on Qwen2-VL-2B). It loaded cleanly onto Apple Silicon MPS in `bfloat16` with 100% parameter compatibility.

### #3. Python 3.15 Dependency Metadata Constraints
* **The Problem**: Python 3.15 caused PyPI to reject newer `colpali-engine` releases (`>= 0.3.14`) due to strict wheel metadata tags (`Requires-Python >=3.10,<3.15` and `torch < 2.14.0`).
* **The Solution**: Configured dependency pinning with `colpali-engine==0.3.8` and installed missing C-extension runtime libraries (such as `greenlet`) for clean execution on Python 3.15.

### #4. Deprecated Gemini Model 404
* **The Problem**: Google deprecated `gemini-2.5-flash` for new API keys, returning `404 NOT_FOUND: This model models/gemini-2.5-flash is no longer available to new users`.
* **The Solution**: Built an automated model fallback chain in `src/generator.py` and updated `src/config.py` to default to `gemini-3.5-flash-lite`, returning responses with 200 OK in ~1.8 seconds.

### #5. Multi-Page Financial Table Boundary Truncation
* **The Problem**: In financial filings, consolidated financial statements (e.g., cash flows, balance sheets) frequently span across 2 or 3 pages. A naive top-1 page retrieval cuts off table headers or subsequent row items.
* **The Solution**: Engineered **Neighbor-Page Expansion** in `src/retriever.py`. Whenever Page $N$ is retrieved, adjacent pages $[N-1, N, N+1]$ are automatically retrieved and deduplicated up to 4 pages, ensuring Gemini receives complete cross-page context.

### #6. Multi-Vector RAM Explosion
* **The Problem**: ColPali multi-vector models produce ~700 vectors per page (dim: 128), which consumes ~350 KB per page in unquantized FP32 (~3.5 GB for 10,000 pages).
* **The Solution**: Configured Qdrant collection with `models.BinaryQuantization(always_ram=True)` and `on_disk=True`. Binary quantization compresses vectors into 1-bit representations in RAM (~32x reduction to ~11 KB per page), keeping full-precision vectors on disk for rescoring during search.

### #7. Legacy Docling Model Incompatibility (`KeyError: 'rt_detr_v2'`) in FastAPI Upload
* **The Problem**: When testing `POST /api/v1/documents/upload` via FastAPI, a 500 error was raised:
  `KeyError: 'rt_detr_v2' / ValueError: The checkpoint you are trying to load has model type rt_detr_v2 but Transformers does not recognize this architecture`.
  This occurred because `ingestion_service.ingest_document()` was still calling the old Strategy 1 `parser_service.chunk_document()` (Docling). When `colpali-engine` was installed, it installed `transformers==4.47.1`, whose config mapping does not support Docling's `rt_detr_v2` layout detection checkpoint.
* **The Solution**: Decoupled `app/services/ingestion.py` completely from Docling. For PDF files, `ingest_document()` now routes directly to `src.pipeline.index_pdf_bytes()` (pypdfium2 rasterization + ColQwen2 encoding + Qdrant Late Interaction multi-vector storage + Cloudflare R2 image persistence), saving lightweight relational `Chunk` records in PostgreSQL for database tracking. Verified `POST /api/v1/documents/upload` returns `201 Created` and `POST /api/v1/chat/query` returns `200 OK` with grounded citations.

---

## 5. Next Steps (Phase 2 & Phase 3)

With Phase 1 complete and connected to FastAPI:
1. **Phase 2**: Benchmarking on `vidore/tatdqa_test` measuring NDCG@5, Recall@1/3, MRR@5, query latency, and unquantized vs. binary quantized RAM reduction.
2. **Phase 3**: Gradio Web App with cited screenshot gallery and deployment on Hugging Face Spaces with ZeroGPU.
