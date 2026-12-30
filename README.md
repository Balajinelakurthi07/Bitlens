# BitLens

**Ask the report. See the source.** Search financial charts, tables and footnotes as page images, then check the answer against the original PDF.

[Try the live demo](https://bitlens.onrender.com/#demo) · [Watch in 1080p with sound](https://github.com/Balajinelakurthi07/Bitlens/raw/refs/heads/main/docs/media/BitLens-X-1080p.mp4) · [Architecture](#architecture) · [Project structure](#project-structure) · [Benchmarks](#retrieval-results) · [Paper and BibTeX](#references--citations)

[![29-second recording of BitLens answering a Tesla question and opening the cited page](docs/media/bitlens-walkthrough.gif)](https://github.com/Balajinelakurthi07/Bitlens/raw/refs/heads/main/docs/media/BitLens-X-1080p.mp4)

*Signed-in session · 29 seconds · Wait time shortened. The column outlines are video annotations.* [Download the original MP4](docs/media/BitLens-X-1080p.mp4)

## Why visual retrieval?

Imagine a chart where **1.4%** and **2.6%** sit above the Q2 and Q3 bars. A text extractor can preserve both numbers while losing their relationship to the quarters. BitLens indexes the page visually so the model can inspect the chart alongside its labels.

**Try it** — choose the operating margin question. Tesla’s Q3 2026 update reports 1.4% for Q2 and 2.6% for Q3 on page 4, a rise of **1.2 percentage points**.

![Tesla Q3 financial summary and source citations](docs/media/workspace.png)

The browser demo includes a single Tesla page and three prewritten answers. The signed-in workspace searches authorized documents and streams Gemini output.

## Architecture

[![BitLens architecture from access control and ingestion through visual retrieval, evaluation and cited answers](Bitlens.png)](Bitlens.png)

[Open the diagram at full size](Bitlens.png) · [Implementation notes](docs/ARCHITECTURE.md)

The diagram follows a report from upload to a cited answer. In the current implementation, signed sessions determine department access and the optional judge evaluates answers in the background after streaming.

### How it works

1. **Index the report.** FastAPI checks the PDF hash within the department. For a new report, PDFium renders each page and ColQwen2.5 encodes it as a set of vectors. BitLens stores page images separately from the Qdrant index.
2. **Find the evidence.** The same encoder represents the question as token vectors. Qdrant filters eligible documents, ranks their pages, and returns the strongest matches. The retriever adds nearby pages when space allows.
3. **Answer and verify.** Gemini reads the selected images. The browser receives the source list first, then the answer. Click a citation to inspect the page. The optional evaluation runs after generation.

### Engineering choices

- **Retrieval** uses ColPali-style late interaction. For each query token, MaxSim finds its best visual patch match on a page, then sums those similarities to rank pages.
- **Storage** uses binary quantization with oversampling and full-precision rescoring. One bit per component uses 1/32 of the raw FP32 representation. The original vectors, index and application still consume storage and memory.
- **Evidence** includes adjacent pages for tables spanning page breaks. Each streaming source ID maps to a document and page, so two reports can both cite page 8.
- **Delivery** sends source metadata before generated text. Open **Behind this answer** for search time, matched pages, adjacent context and model evaluation. A judge score is a diagnostic, not independent verification.

## Retrieval results

NDCG@5 measures ranking quality. These are recorded experiments from the [benchmark report](benchmarks/BENCHMARK_REPORT.md), not end-to-end answer accuracy.

| Dataset | FP32 | Binary + rescoring | Absolute change |
| --- | ---: | ---: | ---: |
| ViDoRe TAT-DQA | 0.7928 | 0.7922 | −0.0006 |
| ViDoRe v3 Finance EN | 0.4817 | 0.4813 | −0.0004 |
| FinanceBench | 0.6131 | 0.6131 | 0.0000 |

[Evaluation scripts and saved results](benchmarks/) · [Detailed architecture](docs/ARCHITECTURE.md)

## Project structure

```text
Bitlens/
├── src/
│   ├── main.py                 # FastAPI, sessions, upload jobs and streaming
│   ├── config.py               # Model and service configuration
│   ├── pdf_processor.py        # PDFium rendering and JPEG preparation
│   ├── storage.py              # R2, S3-compatible or local page storage
│   ├── encoder.py              # ColQwen2.5 client and local inference
│   ├── modal_encoder.py        # Serverless GPU worker
│   ├── vector_store.py         # Qdrant, MaxSim, binary quantization and filters
│   ├── retriever.py            # Document diversity and neighboring pages
│   ├── generator.py            # Gemini generation and source references
│   ├── judge.py                # Citation checks and visual evaluation
│   └── cache.py                # Local LRU or Redis answer cache
├── web/
│   ├── src/
│   │   ├── main.tsx           # React landing page and authentication
│   │   ├── Workspace.tsx      # Chat, citations and evidence viewer
│   │   ├── Ingestion.tsx      # Upload and indexing progress
│   │   ├── Visual.tsx         # Demo questions, charts and motion
│   │   ├── api.ts             # HTTP client and streaming renderer
│   │   └── style.css          # Responsive styles and animations
│   ├── vite.config.ts         # Frontend build and local API proxy
│   └── smoke.mjs              # Desktop and mobile browser checks
├── benchmarks/
│   ├── eval_tatdqa.py         # Table retrieval
│   ├── eval_vidore_v3.py      # Financial report retrieval
│   ├── eval_financebench.py   # Evidence page retrieval
│   ├── eval_llm_judge.py      # Answer evaluation
│   └── BENCHMARK_REPORT.md    # FP32 and binary retrieval results
├── Bitlens.png                # System architecture diagram
├── docs/
│   ├── ARCHITECTURE.md        # Design and implementation notes
│   └── media/                 # Video, screenshots and animations
├── tests/                     # API, retrieval, rendering and evaluation tests
├── requirements.txt           # Development dependencies
├── requirements-prod.txt      # Remote-inference deployment dependencies
└── Dockerfile                 # Vite build and FastAPI runtime
```

## Try the guided demo

Use Node.js 24 and npm. No API keys are needed for the sample report.

```sh
npm --prefix web ci
npm --prefix web run dev -- --host 127.0.0.1 --port 5176
```

Open [the guided demo](http://127.0.0.1:5176/#demo). The frontend uses React, TypeScript, Vite, Canvas, CSS motion and self-hosted fonts.

## Run the signed-in workspace

Use Python 3.11 and install the web dependencies above. From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm --prefix web run build
```

Create a private `.env` using [.env.example](.env.example) as a reference. Omit unused cloud settings and placeholders.

| Setting | Purpose |
| --- | --- |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Use a vision model available to your account for answers and evaluation. |
| `SECRET_KEY` | Set a long random signing secret. Without one, sessions expire on restart. |
| `SIGNUP_INVITE`, `SIGNUP_DEPARTMENT` | Set a separate private code to enable registration for one department. The default department is finance. Unset the code to close registration. |
| `DATABASE_URL` | PostgreSQL for durable accounts. Without it accounts live in memory. |
| `QDRANT_URL`, `QDRANT_API_KEY` | Remote index. Omit for embedded development storage. |
| `R2_*` | Optional object storage. Local pages default to `storage/pages`. |

Generate each secret separately with `python -c "import secrets; print(secrets.token_urlsafe(48))"`. Never put an invitation or API key in the frontend.

Choose an encoder:

- For local inference install `python -m pip install colpali-engine accelerate`. The first use downloads model weights.
- For a managed GPU, configure Modal and run `modal deploy src/modal_encoder.py`. This uses billable compute. The slim Docker image relies on the remote worker.

```sh
uvicorn src.main:app --host 127.0.0.1 --port 8000
```

Open [BitLens](http://127.0.0.1:8000), select **Sign in → Have an invitation?**, create an account, and upload a PDF you can share with the configured providers. Uploads are limited to 32 MiB and 250 pages. Wait for indexing before asking a question. Each query is independent.

### Upload progress and duplicate detection

The upload panel tracks transfer, duplicate checks, rendering, page storage, encoding and indexing. BitLens compares the SHA-256 of the original PDF bytes within the selected department. Renaming a file preserves its identity. Modified files receive a new ID.

A repeat upload opens the existing report. Simultaneous uploads share an in-process job in the single-worker deployment. Failed batches stay out of search until a retry completes. Older records need a verified PDF hash before duplicate detection can match them.

### Effective dates and version history

1. Upload Friendly Analytics' 2025 leave policy as **New document** with **Effective from** set to `2025-01-01`.
2. Upload the changed PDF, select **Revision of** the existing policy and enter `2026-01-01`. Check the department and short ID if names overlap.
3. Ask the same question with **As of** set to December 31 and January 1. **History** opens a specific revision. **Today** returns to the current UTC day.

| Identifier | Meaning |
| --- | --- |
| SHA-256 | Identical PDF bytes within a department reuse the existing ingestion. Reusing those bytes as another revision is unsupported. |
| `series_id` | Stable policy identity inherited from the first document. For integrations, persist the mapping from the source system's policy ID to this value. |
| `doc_id` | One indexed PDF. Citations keep pointing at this revision. |
| `valid_from`, `valid_to` | Inclusive start and exclusive end in UTC calendar days. A null end means no successor. |

Send `valid_from` (YYYY-MM-DD) with multipart `POST /api/upload`. New documents default to today. Revisions require both `series_id` and `valid_from`. Check the job's final status for conflicts. Only one revision per series per day is supported. Existing undated PDFs each start a separate series with an unknown start. Review legacy duplicates manually.

Use `GET /api/documents?as_of=2026-01-01` for effective documents and authorized history. Both query endpoints accept the optional JSON field `as_of`. Set the date explicitly for historical questions. The server computes each end from the next published start before filtering Qdrant by eligible document IDs. Scheduling or backfilling a revision requires no edits to historical vectors. This represents policy effective dates, not what the system knew at a past instant.

The design follows [Kimball's effective intervals](https://www.kimballgroup.com/2008/09/slowly-changing-dimensions-part-2/), [dbt's stable snapshot key](https://docs.getdbt.com/docs/build/snapshots), and [LlamaIndex's separate document IDs and hashes](https://github.com/run-llama/llama_index/blob/main/llama-index-core/llama_index/core/ingestion/pipeline.py). See [the three-policy integration test](tests/test_versions.py).

### Comparing revisions and tracing answers

Open **Compare dates** in the signed-in workspace to ask about two snapshots. LangGraph runs both retrievals, retries missing evidence once when possible and requires pages from both dates before generation. Choose a single report to follow the same policy across revisions.

Each upload and query returns an `X-Trace-ID`. Optional shared services include PostgreSQL for revision metadata, Redis for caching and quotas, RQ for ingestion and Langfuse for tracing. The default setup still runs in one process.

[Deployment, migration, test evidence and limitations](docs/OPERATIONS.md) · [Mermaid diagram source](docs/bitlens.mmd)

### API and operations

- The [local API reference](http://127.0.0.1:8000/docs) lists endpoints. Use a bearer token from login for workspace calls. Role headers and passwordless demo logins are disabled.
- `POST /api/query/stream` emits newline-delimited JSON events. Handle `status`, `sources`, `delta`, then `done` or `error`. Disable reverse-proxy buffering. `POST /api/query` still returns a single JSON object.
- The Dockerfile builds the frontend and serves it through FastAPI on port 7860. Run one worker while cache, jobs and evaluation state live in memory.
- Access is shared within a department. Before deployment, rotate legacy secrets, review existing accounts and department assignments, configure HTTPS, request limits and provider budgets, and verify access with non-sensitive reports. Keep private uploads behind trusted invitations.

### Checks

```sh
python -m pytest -q
npm --prefix web run build
# With the Vite server running on 5176 and Chrome installed
npm --prefix web test
```

Tests mock model calls. Verify the configured GPU, index, storage and Gemini model together before advertising live inference.

## Evaluation and verification

The benchmark runners use external datasets and inference services. Review the individual [scripts](benchmarks/) before running them with billable credentials.

```sh
python -m benchmarks.eval_tatdqa --limit 100
python -m benchmarks.eval_vidore_v3 --limit 50
python -m benchmarks.eval_financebench --limit 25
python -m benchmarks.eval_llm_judge --mode financebench --limit 10
```

<details>
<summary>Original concept and motion studies</summary>

![45-second concept animation with illustrative data](docs/media/bitlens-demo.gif)

![Solar, Aurora and Prism motion studies](docs/media/bitlens-neon.gif)

</details>

## References & Citations

BitLens adapts the visual late-interaction approach introduced in **ColPali**. The implementation uses the [ColQwen2.5 checkpoint](https://huggingface.co/vidore/colqwen2.5-v0.2) for page and query embeddings. The original paper describes the retrieval method. The application, deployment and benchmark results above are specific to BitLens.

> **ColPali: Efficient Document Retrieval with Vision Language Models**<br>
> Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo<br>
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
