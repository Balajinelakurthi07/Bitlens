# Strategy 1 (Archived): Text-Centric Hybrid RAG Pipeline

## Overview
Strategy 1 was the initial multi-tenant enterprise RAG implementation built using a text-first document parsing pipeline with multimodal fallback.

```
PDF Document
    │
    ├── Docling Parser (IBM DocLayNet + TableFormer)
    │     ├── TextItem ──► BAAI/bge-small-en-v1.5 ──► PostgreSQL (pgvector + tsvector)
    │     ├── TableItem ──► GFM Markdown / DataFrames ──► PostgreSQL
    │     └── PictureItem ──► Gemini 3.5 Flash Lite (Dense Desc + BM25) ──► PostgreSQL
    │                                                                   ▲
    └── Raw Images ──► Cloudflare R2 (s3://productionrag/...) ──────────┤
                                                                        │
Query ──► Hybrid Retrieval (Vector + BM25) ──► MS-MARCO Reranker ───────┤
                                                                        ▼
Groq LLM (qwen3.8-27b) ──[If refused/unanswerable]──► Direct Gemini Vision Fallback
```

---

## Key Components

1. **Document Ingestion (`app/services/parser.py`)**:
   - Extracted text, native tables (split into 30-row markdown slices if >50 rows), and pictures using Docling (`DocumentConverter`).
   - Picture enrichment: Called `gemini-3.5-flash-lite` with structured output schema `ChartHybridIndex` (`dense_description` + `bm25_keywords`).
   - Stored raw image assets in Cloudflare R2 via `boto3`.

2. **Storage & Database (`app/models/`, `app/services/storage.py`)**:
   - PostgreSQL 16 with `pgvector` extension and `tsvector` column for full-text search.
   - S3-compatible Cloudflare R2 bucket (`productionrag`) for document and image binaries.

3. **Hybrid Retrieval & Reranking (`app/services/retrieval.py`, `app/services/reranker.py`)**:
   - Dense vector retrieval (`bge-small-en-v1.5`, 384 dims, cosine distance).
   - Lexical sparse search using PostgreSQL `ts_rank_cd` on `tsvector`.
   - Combined via Reciprocal Rank Fusion (RRF) or weighted score.
   - Cross-encoder reranking via `cross-encoder/ms-marco-MiniLM-L-6-v2`.

4. **Grounded Generation & Visual Fallback (`app/services/generator.py`)**:
   - Strict audit system prompt requiring zero outside knowledge and mandatory citations `[Doc: <file>, Page: <p>]`.
   - Primary LLM: Groq API (`qwen/qwen3.8-27b`).
   - Direct image fallback: If Groq refused or if the chunk was visual, fetched the raw image bytes from R2 and passed them directly to Gemini Vision.

---

## Why Strategy 1 is Being Deprecated

1. **Vector Graphics & Chart De-structuring**:
   - In modern financial reports (e.g. Tesla 10-Q / earnings presentations), charts are often drawn as **vector paths with floating text strings** rather than single embedded raster images.
   - Docling's layout model frequently classifies these chart regions as orphan text fragments (`2,000,000`, `Jan-2026`) instead of a single `PictureItem` (as seen with the page 8 Robotaxi chart), causing critical data loss in RAG.
2. **Table Splitting & Complex Geometry Fragility**:
   - Borderless, multi-level financial tables frequently fail cell-matching in TableFormer (`MatchingPostProcessor WARNING 91 of 95 pdf cells matched neither a row nor a column band`).
3. **High Latency & Multi-Stage Failure Points**:
   - Converting a 30-page PDF required multiple heavy models: OCR (RapidOCR) + Layout (Heron) + Table Structure (TableFormer) + Vision Captioner (Gemini Flash) + Embedder (BGE) + Cross-Encoder + Generator. A failure in any stage cascades downstream.

---

## Status
Archived in place. Replaced by **Strategy 2 (Visually Grounded ColQwen2.5 + Qdrant + Gemini RAG)**.
