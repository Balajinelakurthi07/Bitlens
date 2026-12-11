# BitLens

### Zero-OCR Visual Document Intelligence Engine for Dense Financial Filings

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-Multi--Vector%20BQ-DC244C)
![Modal](https://img.shields.io/badge/Modal-Serverless%20GPU-00D26A)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Evaluation & Verification](#evaluation--verification)
- [Development](#development)

---

## Overview

BitLens is a production Vision-RAG (VisRAG) engine built for dense financial documents such as SEC 10-K filings, earnings decks, and multi-page balance sheets. Traditional RAG pipelines fail on complex financial documents because OCR and text chunking scramble multi-column tables, footnotes, and charts. Instead of extracting fragile text, BitLens combines five core layers:

- **Zero-OCR Visual Indexing:** Renders PDF pages as high-resolution images and encodes up to 768 spatial visual patches per page using **ColQwen2.5**.
- **Asymmetric Binary Quantization:** Compresses multi-vector page matrices by **32x** in RAM (`1-bit` RAM index + `8x` oversampled `float32` disk rescoring) with `<0.1%` accuracy loss.
- **Multi-Page Context Recovery:** Expands top hits to `[N, N+1, N-1]` in reading order so tables and footnotes split across page breaks stay intact.
- **Zero-Trust Multi-Tenancy:** Enforces department-level ACL filters (`department_id`) inside Qdrant pre-filtering before vector scoring runs.
- **Grounded Visual Synthesis:** Sends high-resolution page screenshots to **Gemini 3.5 Flash Lite** and extracts verifiable inline `[Page X]` citations.

---

## Key Features

### Spatial Late-Interaction Retrieval
- **Layout-Preserving Patch Embeddings:** Uses `vidore/colqwen2.5-v0.2` with aspect-ratio-preserving resizing so wide financial tables and small footnote numbers remain sharp without distortion.
- **Native `MAX_SIM` Scoring:** Evaluates token-to-patch late interaction directly inside Qdrant (`MultiVectorComparator.MAX_SIM`), matching every query term to its strongest visual patch on each page.
- **Serverless GPU Auto-Fallback:** Runs batched RPC encoding on Modal (`["L4", "A10G", "L40S", "T4"]`) with automatic fallback to local Apple Silicon (`MPS`) or `CPU` when offline.

### 32x Memory Compression & Speed
- **Two-Tier Storage Engine:** Pins 1-bit binary quantized page fingerprints in RAM (`always_ram=True`) while keeping full-precision `float32` vectors on SSD disk (`on_disk=True`, `hnsw_config(m=0)`).
- **Sub-100ms Search Latency:** Scans 1-bit RAM vectors first and rescores the top `8.0x` oversampled candidates against `float32` vectors on disk—delivering `4.3–60.3 ms` P50 search latency across thousands of pages.
- **Idempotent Page Upserts:** Generates deterministic `UUID5` point IDs from `{doc_id}_page_{page_num}` so re-ingesting updated filings overwrites stale pages cleanly.

### Auditable Financial Synthesis
- **Neighbor-Page Expansion (`[N, N+1, N-1]`):** Automatically pulls adjacent pages around top Qdrant hits and sorts them in natural reading order, lifting multi-page `Recall@5` by **+5.8%**.
- **High-Resolution Vision Inspection:** Configures Gemini 2.5 Flash with `MEDIA_RESOLUTION_HIGH` and structured `thinking_budget` for exact numerical fidelity across dense tables and charts.
- **Strict Refusal & Inline Citations:** Enforces `[Page X]` citations on every factual claim and refuses to speculate when evidence is absent from retrieved pages.

---

## Architecture

![BitLens Architecture](Bitlens.png?v=2)

> Want the deep dive? See [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md) for Mermaid sequence and dataflow diagrams, module-by-module code pointers, and quantization tradeoffs.

---

## Tech Stack

### Vision Encoding & VLM Synthesis
- **ColQwen2.5 (`vidore/colqwen2.5-v0.2`)** via `colpali-engine` & PyTorch (`bfloat16` / `float16`)
- **Modal Serverless GPUs** (`L4`, `A10G`, `L40S`, `T4` automatic scheduling + persistent Hugging Face volume cache)
- **Google Gemini 3.5 Flash Lite** (`google-genai` SDK with `MEDIA_RESOLUTION_HIGH` and `gemini-2.5-flash-lite` cascade fallback)

### Vector Storage, Persistence & API
- **Qdrant Cloud** (Multi-vector `MAX_SIM` comparator, Asymmetric Binary Quantization, pre-filtered multi-tenancy)
- **Cloudflare R2** (S3-compatible object storage for rendered JPEG page screenshots)
- **Neon Postgres** (Document catalog, tenant metadata, and audit records)
- **FastAPI & Uvicorn** (Async REST API and interactive web UI)

---

## Project Structure

```text
BitLens/
├── src/
│   ├── modal_encoder.py     # Serverless Modal GPU worker (ColQwen2.5 batch encoder)
│   ├── encoder.py           # Unified RPC client with local MPS/CPU fallback
│   ├── vector_store.py      # Qdrant MAX_SIM collection, Binary Quantization & ACL filters
│   ├── retriever.py         # Multi-doc retriever + [N, N+1, N-1] neighbor expansion
│   ├── generator.py         # Gemini 3.5 Flash Lite high-res VLM synthesis & citation parser
│   ├── judge.py             # VLM-as-a-Judge auditor (faithfulness, citation & correctness)
│   ├── pdf_processor.py     # PDF-to-image renderer (pypdfium2 / Pillow)
│   ├── storage.py           # Cloudflare R2 + local fallback page storage
│   ├── pipeline.py          # Unified ingestion & query pipeline
│   └── config.py            # Pydantic environment & model settings
├── app/                     # FastAPI REST API, Neon Postgres models & auth
├── app.py                   # Interactive Gradio web UI
├── benchmarks/
│   ├── eval_tatdqa.py       # TAT-DQA table retrieval benchmark
│   ├── eval_vidore_v3.py    # ViDoRe V3 Finance multi-page retrieval + neighbor ablation
│   ├── eval_financebench.py # PatronusAI FinanceBench SEC 10-K evaluation
│   ├── eval_llm_judge.py    # End-to-end VLM-as-a-Judge faithfulness & correctness evaluator
│   └── BENCHMARK_REPORT.md  # Consolidated FP32 vs. Binary Quantization report
├── docs/
│   └── ARCHITECTURE.md      # Mermaid diagrams, module pointers & design tradeoffs
└── tests/                   # Unit and integration test suite
```

---

## Prerequisites

* **Python** `>= 3.11`
* **Modal CLI** (`modal token new` for serverless GPU encoding; optional if running locally on Apple Silicon `MPS`)
* **Cloud Accounts:** Qdrant Cloud (free 1 GB tier holds ~50,000+ binary-quantized pages), Google AI Studio (`GEMINI_API_KEY`), Cloudflare R2, and Neon Postgres

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Balajinelakurthi07/BitLens.git
cd BitLens
```

### 2. Create virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Deploy the serverless GPU encoder

```bash
modal token new
modal deploy src/modal_encoder.py
```

---

## Configuration

Create a `.env` file in the project root:

```env
# Multimodal Synthesis (Required)
GEMINI_API_KEY=your_google_ai_studio_key
GEMINI_MODEL=gemini-3.5-flash-lite

# Qdrant Vector Store (Cloud recommended for Rust SIMD Binary Quantization)
QDRANT_URL=https://your-cluster.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key
QDRANT_COLLECTION=financial_reports_colqwen

# Object Storage & Metadata
R2_ENDPOINT_URL=https://your-account.r2.cloudflarestorage.com
R2_ACCESS_KEY_ID=your_r2_access_key
R2_SECRET_ACCESS_KEY=your_r2_secret_key
R2_BUCKET_NAME=productionrag
DATABASE_URL=postgresql://user:pass@your-neon-host/bitlens
```

---

## Usage

### Start the API & web interface

```bash
uvicorn app.main:app --reload --port 8000
```

Or launch the interactive Gradio UI:

```bash
python app.py
```

### Ingest a financial PDF & query via API

```bash
# 1. Upload a PDF scoped to a department
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "file=@apple_10k_2025.pdf" \
  -F "department_id=finance"

# 2. Ask a multi-page financial question
curl -X POST "http://localhost:8000/api/v1/chat/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Compare Q3 operating income and gross margin year-over-year.",
    "department_id": "finance"
  }'
```

### Run the evaluation suite

```bash
# Quick slice checks
python benchmarks/eval_tatdqa.py --limit 100
python benchmarks/eval_vidore_v3.py --limit 50
python benchmarks/eval_financebench.py --limit 25

# Full dataset evaluations (updates benchmarks/BENCHMARK_REPORT.md)
python benchmarks/eval_tatdqa.py --full
python benchmarks/eval_vidore_v3.py --full
python benchmarks/eval_financebench.py --full

# End-to-end VLM-as-a-Judge audit (FinanceBench or live Qdrant corpus)
python benchmarks/eval_llm_judge.py --mode financebench --limit 10
python benchmarks/eval_llm_judge.py --mode live --department finance --queries "What were Q3 revenues?"
```

---

## How It Works

1. **Page Rendering:** Uploaded PDFs are rendered into crisp RGB page images (`150–200 DPI` JPEG) without running brittle OCR or text splitters, and uploaded to Cloudflare R2.
2. **Batched GPU Patch Encoding:** Page bytes are streamed in RPC chunks (`24` pages/call, `batch_size=8`) to `ColQwenRemoteEncoder` on Modal, producing ~768 normalized `128-dim` visual patch vectors per page.
3. **Asymmetric Indexing:** Qdrant stores the full `float32` patch matrix on disk (`on_disk=True`) and pins a 1-bit binary quantized copy in RAM (`always_ram=True`), achieving a **32x memory reduction**.
4. **Pre-Filtered `MAX_SIM` Search:** When a query arrives, Qdrant filters by `department_id` / `doc_id`, scans 1-bit RAM vectors, pulls `8.0x` oversampled candidates, and rescores exact `MAX_SIM` scores against `float32` vectors on disk.
5. **Neighbor Expansion:** `VisualRetriever` expands top hits to `[N, N+1, N-1]` (capped at 4 pages) and sorts them in reading order so split tables stay complete.
6. **Page-Cited Synthesis:** Gemini 3.5 Flash Lite inspects the retrieved page images at `MEDIA_RESOLUTION_HIGH` and generates an audited answer with inline `[Page X]` citations.

---

## Evaluation & Verification

### Cross-Benchmark Quantization & Retrieval Results

Evaluated comparing **Run A (FP32 Unquantized Baseline)** vs. **Run B (Asymmetric Binary Quantization: `float32` query vs. `1-bit` document + `8.0x` oversampled rescoring)**:

| Benchmark | Dataset Scope | Run A NDCG@5 (FP32) | Run B NDCG@5 (1-Bit) | NDCG Delta | Key Recall Metric | Index RAM (FP32 → 1-Bit) | P50 Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **TAT-DQA** | 1,663 pairs (277 pages) | `0.7928` | **`0.7922`** | `-0.0006` (`<0.1%`) | **`84.1%` Recall@3** (+13.4 pts vs. ColPali) | `102.12 MB` → **`3.19 MB` (32.0x)** | `5.0 ms` |
| **ViDoRe V3 Finance** | 1,854 queries (2,942 pages) | `0.4817` | **`0.4813`** | `-0.0004` (`<0.1%`) | **`85.7%` Recall@5** (+5.8% neighbor boost) | `1084.58 MB` → **`33.89 MB` (32.0x)** | `60.3 ms` |
| **FinanceBench** | 150 SEC 10-K questions | `0.6131` | **`0.6131`** | `0.0000` (`0.0%`) | **`69.3%` Recall@3** | `61.93 MB` → **`1.94 MB` (31.9x)** | `4.3 ms` |

### Ablation Highlights

* **Neighbor-Page Expansion (`[N-1, N, N+1]`):** Lifted ViDoRe V3 Finance `Recall@5` from **`79.83%`** (single-page) to **`85.65%`** (**`+5.8%`**).
* **Zero-Loss Compression Gate:** Passed `< 2.0%` NDCG degradation threshold across all three benchmarks with **< 0.1% actual loss** and **~32x RAM savings**.

---

## Development

### Run tests & verify Modal worker

```bash
modal run src/modal_encoder.py
pytest -v
```

### Roadmap

* [ ] Hugging Face Spaces live deployment with preloaded sample SEC 10-K filings
* [ ] 60-second UI & citation walkthrough video
* [ ] Exact/semantic query cache (`(department_id, doc_id, query)`) for `<15 ms` repeat queries
* [ ] Runtime latency & user feedback telemetry logging in Neon Postgres

---

## References & Citations

BitLens's OCR-free visual patch indexing and late-interaction `MAX_SIM` retrieval architecture is built on the official **ColPali** framework:

> **ColPali: Efficient Document Retrieval with Vision Language Models**  
> Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo  
> *ICLR 2025* • [arXiv:2407.01449](https://arxiv.org/abs/2407.01449)

```bibtex
@inproceedings{faysse2025colpali,
  title={ColPali: Efficient Document Retrieval with Vision Language Models},
  author={Faysse, Manuel and Sibille, Hugues and Wu, Tony and Omrani, Bilel and Viaud, Gautier and Hudelot, C{\'e}line and Colombo, Pierre},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  url={https://arxiv.org/abs/2407.01449}
}
```
