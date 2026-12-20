# BitLens

**Ask the report. See the source.** Search financial charts, tables and footnotes as page images, then check the answer against the original PDF.

[Watch the 21-second walkthrough](docs/media/bitlens-launch.mp4) · [Try locally](#try-the-guided-demo) · [Architecture](docs/ARCHITECTURE.md) · [Benchmarks](benchmarks/BENCHMARK_REPORT.md)

![BitLens animated concept showing search, streaming and source inspection](docs/media/bitlens-demo.gif)

*45-second concept animation with illustrative figures.* [Watch the recorded interface](docs/media/bitlens-launch.mp4) · [View the landing page](docs/media/home.png)

## Why visual retrieval?

Imagine a chart where **1.4%** and **2.6%** sit above the Q2 and Q3 bars. A text extractor can preserve both numbers while losing their relationship to the quarters. BitLens indexes the page visually so the model can inspect the chart alongside its labels.

**Try it** — choose the operating margin question. Tesla’s Q3 2026 update reports 1.4% for Q2 and 2.6% for Q3 on page 4, a rise of **1.2 percentage points**.

![Tesla Q3 financial summary and source citations](docs/media/workspace.png)

The browser demo includes a single Tesla page and three prewritten answers. The signed-in workspace searches authorized documents and streams Gemini output.

### Solar, Aurora and Prism

![Three color treatments for the BitLens animated indicator](docs/media/bitlens-neon.gif)

The web interface respects reduced-motion preferences.

## How it works

```mermaid
flowchart LR
  PDF[PDF pages] --> Images[Rendered images]
  Images --> Encoder[ColQwen2.5]
  Encoder --> Index[Qdrant multivectors]
  Ask[Question] --> Tokens[Query embeddings]
  Tokens --> Rank[Filtered MaxSim search]
  Index --> Rank
  Rank --> Context[Matches + neighbors]
  Context --> Vision[Gemini]
  Vision --> UI[Streamed answer and citations]
  Vision --> Judge[Background model evaluation]
```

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
