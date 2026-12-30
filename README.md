# BitLens

**Ask the report. See the source.** Search financial charts, tables and footnotes as page images, then check the answer against the original PDF.

[Try the live demo](https://bitlens.onrender.com/#demo) · [Watch in 1080p with sound](https://github.com/Balajinelakurthi07/Bitlens/raw/refs/heads/main/docs/media/BitLens-X-1080p.mp4) · [Architecture](#architecture) · [Project structure](#project-structure) · [Benchmarks](#retrieval-results) · [Live checks](#live-deployment-checks) · [Paper and BibTeX](#references--citations)

[![29-second recording of BitLens answering a Tesla question and opening the cited page](docs/media/bitlens-walkthrough.gif)](https://github.com/Balajinelakurthi07/Bitlens/raw/refs/heads/main/docs/media/BitLens-X-1080p.mp4)

*Signed-in session · 29 seconds · Wait time shortened. The column outlines are video annotations.* [Download the original MP4](docs/media/BitLens-X-1080p.mp4)

## Why visual retrieval?

Imagine a chart where **1.4%** and **2.6%** sit above the Q2 and Q3 bars. A text extractor can preserve both numbers while losing their relationship to the quarters. BitLens indexes the page visually so the model can inspect the chart alongside its labels.

**Try it** — choose the operating margin question. Tesla’s Q3 2026 update reports 1.4% for Q2 and 2.6% for Q3 on page 4, a rise of **1.2 percentage points**.

![Tesla Q3 financial summary and source citations](docs/media/workspace.png)

The browser demo includes a single Tesla page and three prewritten answers. The signed-in workspace searches authorized documents and streams Gemini output.

## Architecture

### 1. System architecture

```mermaid
flowchart TB
  U([React workspace]) --> A["FastAPI · signed session<br/>Department access and Redis limits"]
  subgraph INDEX["01 · Index a report"]
    W["Neon queue or optional RQ<br/>SHA-256 duplicate check"] -->|New PDF| P["PDFium renders pages<br/>Modal encodes with ColQwen2.5"]
    P --> V[("Qdrant · page vectors<br/>R2 · page images")]
    V -->|Publish| N[("Neon · dated revisions")]
  end
  subgraph SEARCH["02 · Find evidence"]
    D["Select authorized dates<br/>and document scope"] --> C{"Answer mode"}
    C -->|Fast| K["Redis answer cache"]
    K -->|Miss| R["Query vectors · Redis or Modal<br/>Qdrant MaxSim and R2 pages"]
    C -->|Verified| R
    R -->|Evidence| G["Gemini · versioned prompts"]
  end
  A -->|Upload| W
  A -->|Question| D
  N -.->|Eligible revisions| R
  G -->|Fast| F["Stream immediately<br/>Optional audit after delivery"]
  G -->|Verified| J["Private draft · visual judge<br/>One revision if needed"]
  J -->|Pass| Y([Cited answer])
  J -->|Failed or unavailable| B([Withhold answer])
  F --> Y
  K -->|Hit| Y
  R -->|No evidence| B
  classDef safe fill:#dff6ed,stroke:#389477,color:#143b33
  classDef hold fill:#fff0dc,stroke:#cb8943,color:#543611
  class U,Y safe
  class B hold
  style INDEX fill:#effbf6,stroke:#94bfae,color:#17372a
  style SEARCH fill:#eff5ff,stroke:#9aafd2,color:#142b53
```

[Mermaid source](docs/bitlens.mmd) · [Full-size PNG](docs/runtime.png) · [Implementation notes](docs/ARCHITECTURE.md)

Redis caches Fast answers and query vectors for up to one hour. A Fast answer hit skips retrieval and generation. A vector hit skips only query encoding. Both modes enforce department access and use dated document revisions. Redis also tracks limits and audit status. Neon holds durable upload jobs, with RQ available as an alternative.

### 2. Request tracing and verification

<details>
<summary>Show the Mermaid sequence from request entry to response and review</summary>

```mermaid
sequenceDiagram
    participant UI as React
    participant API as FastAPI
    participant AI as Gemini
    participant T as Logs / Langfuse
    UI->>API: Ask a question
    API->>T: Start trace · access and revisions
    API-->>UI: X-Trace-ID and progress
    API->>T: Cache and retrieval spans
    alt Fast · answer hit
        API-->>UI: Cached answer and sources
    else No matching pages
        API-->>UI: No evidence · skip generation
    else Fast · new answer
        API->>AI: Question and source images
        AI-->>API: Text chunks
        API-->>UI: Stream answer and finish
        opt Background audit
            API->>AI: Review delivered answer
            AI-->>API: Score available by audit ID
        end
    else Verified · fresh review
        loop Up to two drafts
            API-->>UI: Progress only
            API->>AI: Generate private draft
            API->>API: Check source IDs and dates
            API->>AI: Review valid draft against images
            AI-->>API: Grounding and citation scores
        end
        API-->>UI: Approved answer or safe message
    end
    API->>T: Record timing and outcome
```

</details>

[Mermaid source](docs/trace.mmd) · [Full-size PNG](docs/trace.png)

Use the response’s `X-Trace-ID` to correlate logs and optional Langfuse spans. Verified requests record attempts, review time, regeneration and outcome in `verification.result`. A judge pass alone cannot measure factual accuracy.

### 3. AI quality and releases

<details>
<summary>Show the Mermaid workflow for CI, fresh evaluations and baseline changes</summary>

```mermaid
flowchart TB
  A["Model or prompt change"] --> B["Versioned release"]
  B --> C["GitHub Actions · push or pull request"]
  C --> D["API tests<br/>Cache isolation and draft blocking"]
  C --> E["Offline replay · local Qdrant<br/>Six saved questions and answers"]
  D --> F{"Checks pass?"}
  E -->|Ranking, numbers and citations| F
  F -->|Yes| G([CI passes])
  F -->|No| H["Inspect failures"]
  B -.->|Manual| I["Fresh run · Modal and Gemini"]
  I --> J["Review pages, answers and scores"]
  J -->|Approved change| K["Commit baseline and rerun CI"]
  classDef pass fill:#dff6ed,stroke:#389477,color:#143b33
  class G pass
```

</details>

[Mermaid source](docs/quality.mmd) · [Full-size PNG](docs/quality.png) · [Regression methodology](#automated-rag-regression)

### Fast and Verified answers

Choose a mode above the question field in the signed-in workspace. Both query endpoints accept `"mode": "fast"` (default) or `"mode": "verified"`.

- **Fast** streams text immediately on a cache miss. The optional background judge can flag weak support after delivery.
- **Verified** bypasses saved answers. The browser displays sources and animated progress while the server holds the draft. BitLens requires valid source IDs, citations for both dates on comparisons and a visual judge score of 5/5 for both faithfulness and citation precision. A rejected draft gets one revision. If the review still fails or the provider is unavailable, BitLens withholds the answer. Setting `audit: false` cannot disable this check.
- **Limits** The generator and judge can share the same model and make the same mistake. Inspect the cited pages before relying on a result. A second draft can bring the total to four model calls before provider retries.

### Measured latency

| Mode | Median first answer text | Median completion | Completion range |
| --- | ---: | ---: | ---: |
| Fast | 2.08 s | 2.15 s | 1.08–2.39 s |
| Verified | 6.23 s | 6.23 s | 2.87–9.39 s |

[Raw timings](benchmarks/verification-results.json) cover six paired synthetic questions sent sequentially to local FastAPI over HTTP. The run alternated mode order, used live Gemini 3.5 Flash Lite, local Qdrant, a fixed catalog and recorded ColQwen2.5 vectors. Fast background auditing was off. Timing starts at the request and excludes progress messages from first text. These are local client timings, excluding Render, live encoding and browser animation.

Both modes returned the expected number and correct source on all six completed pairs. One Verified answer needed a revision. The first attempt at case six hit HTTP 429 in both modes. Verified withheld the draft and Fast returned a stream error. Both were rerun after the limit cleared. The table excludes those failed attempts. Six simple questions cannot establish a hallucination rate.

A separate live negative check gave the judge a fabricated **$999 million** revenue claim with a valid citation to the page showing **$846 million**. It rejected the claim. [API tests](tests/test_verification.py) separately verify that rejected drafts stay out of both JSON and streaming responses.

Run `python -m benchmarks.verification_latency` with NumPy and Gemini credentials to repeat the comparison. This consumes provider quota. The script spaces pairs to reduce throttling.

### How it works

1. **Index the report.** FastAPI checks the PDF hash within the department. For a new report, PDFium renders each page and ColQwen2.5 encodes it as a set of vectors. BitLens stores page images separately from the Qdrant index.
2. **Find the evidence.** The same encoder represents the question as token vectors. Qdrant filters eligible documents, ranks their pages, and returns the strongest matches. The retriever adds nearby pages when space allows.
3. **Answer and verify.** Gemini reads the selected images. The browser receives the source list first, then the answer. Click a citation to inspect the page. Verified mode checks the draft before releasing any answer text.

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

## Live deployment checks

I tested the [signed-in Render deployment](https://bitlens.onrender.com/) running [6b2396d](https://github.com/Balajinelakurthi07/Bitlens/commit/6b2396d) against four authorized finance reports. I asked which company appeared on the Q3 2026 conference report cover, then repeated the same question with the same scope. Both answers identified Samsung Electronics and linked to page 1.

| Live check | Observed result |
| --- | --- |
| Session across a code deployment | Reloaded the same signed-in tab and queried all four reports without signing in again. |
| First request, cache miss | 30.10 s to first token. Retrieval took 28.81 s, including 27.46 s for query encoding and 376 ms for Qdrant search. |
| Generation and evaluation | Gemini streamed for 1.38 s. The separate judge completed in 6.31 s. The server recorded zero out-of-range citations. |
| Identical request, Redis hit | 4.49 ms cache lookup and **30.49 ms total server time**. No new embedding or Gemini call. |
| Repeat upload of the same 16-page PDF | HTTP 202 in 490 ms. Neon recorded one attempt, duplicate status and 703 ms from job creation to completion. The PDF payload was cleared and the registry count stayed at four. |

These are individual observations. The uncached server span was 39.97 s including the background judge. It measures a different interval from time to first token. The largest measured delay was encoding. A citation within bounds does not establish factual accuracy.

**Local failure tests** · [42 tests passed with disposable PostgreSQL](tests/test_resilience.py). A subprocess exited immediately after claiming a PDF. On startup the next worker recovered it, completed attempt two and released the PDF bytes. A loopback server returned two HTTP 503s to the Google SDK followed by a successful third request. A separate test checked that a stream stops on failure after output begins. No production outage was induced.

**Free-tier trade-off** · Neon persists accepted jobs across web restarts. The worker shares the Render process and pauses while it sleeps. Redis cache entries can disappear on restart. [Deployment instructions and limitations](docs/OPERATIONS.md)

## Project structure

```text
Bitlens/
├── src/
│   ├── main.py                 # FastAPI, sessions, upload jobs and streaming
│   ├── durable.py              # PostgreSQL upload queue and worker recovery
│   ├── gemini.py               # Bounded retries for model requests
│   ├── runtime.py              # Shared services, registry and optional RQ
│   ├── telemetry.py            # Request correlation and Langfuse spans
│   ├── versions.py             # Effective dates and snapshot keys
│   ├── workflow.py             # LangGraph comparison workflow
│   ├── config.py               # Model and service configuration
│   ├── pdf_processor.py        # PDFium rendering and JPEG preparation
│   ├── storage.py              # R2, S3-compatible or local page storage
│   ├── encoder.py              # ColQwen2.5 client and local inference
│   ├── modal_encoder.py        # Serverless GPU worker
│   ├── vector_store.py         # Qdrant, MaxSim, binary quantization and filters
│   ├── retriever.py            # Document diversity and neighboring pages
│   ├── generator.py            # Gemini generation and source references
│   ├── verification.py        # Pre-delivery review and abstention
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
├── docs/
│   ├── runtime.png, trace.png, quality.png  # Architecture diagrams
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
| `SECRET_KEY` | Generate once and retain across deploys. Required on Render. Local sessions use a temporary key if omitted. |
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

A repeat upload opens the existing report. Concurrent identical submissions with matching version details share a pending job in PostgreSQL mode. Failed batches stay out of search until a retry completes. Older records need a verified PDF hash before duplicate detection can match them.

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

Each upload and query returns an `X-Trace-ID`. On Render, Neon holds revision metadata and the durable ingestion queue. Redis handles caches, audit state and quotas. A single worker thread runs inside the free web service. RQ remains an optional separate deployment. Langfuse correlates upload, retrieval, generation and evaluation spans.

[Deployment, migration, test evidence and limitations](docs/OPERATIONS.md) · [Architecture diagrams](#architecture)

### API and operations

- The [local API reference](http://127.0.0.1:8000/docs) lists endpoints. Use a bearer token from login for workspace calls. Role headers and passwordless demo logins are disabled.
- `POST /api/query/stream` emits newline-delimited JSON events. Handle repeated `status` events, `sources`, `delta`, then `done` or `error`. Verified sends one result delta and includes `verification.status` in `done` (passed, abstained, unavailable or no_evidence). Disable reverse-proxy buffering. `POST /api/query` still returns a single JSON object.
- The Dockerfile builds the frontend and serves it through FastAPI on port 7860. Use one web instance for the free deployment. Pending jobs resume after restart or wake.
- Access is shared within a department. Before deployment, rotate legacy secrets, review existing accounts and department assignments, configure HTTPS, request limits and provider budgets, and verify access with non-sensitive reports. Keep private uploads behind trusted invitations.

### Checks

```sh
python -m pytest -q
npm --prefix web run build
# With the Vite server running on 5176 and Chrome installed
npm --prefix web test
```

Tests mock model calls. Verify the configured GPU, index, storage and Gemini model together before advertising live inference.

## Model and prompt releases

[Release v1](src/releases/v1.json) records the encoder, generator, final fallback, retrieval default, generation settings and prompt templates. Open **Behind this answer** to inspect the model, release, retrieval depth and short fingerprints. JSON responses and the final stream event include the full `pipeline` object. The provider version is recorded when supplied. Provider aliases can change upstream.

The answer cache includes a fingerprint of the release and effective settings. A cache hit preserves the original model, including a fallback. For a change, copy v1 to v2, change its ID, set `BITLENS_RELEASE=v2` and restart. Check `GEMINI_MODEL` and `VLM_MODEL_NAME` overrides before rollout or rollback. Changing encoders also requires updating the Modal deployment and reindexing into a separate matching collection.

## Automated RAG regression

[GitHub Actions](.github/workflows/rag.yml) runs on pushes and pull requests. Run locally with Python 3.12, the production requirements and NumPy.

```sh
python -m benchmarks.regression
```

Six fictional North Quay report pages and six questions form the [reviewed baseline](benchmarks/golden/baseline.json). Modal encoded the pages and questions. Local Qdrant ranked the evidence and Gemini generated the answers. The initial capture and local replay both returned the correct page first for **6/6** questions (Recall@5 and nDCG@5 both **1.00**), with the expected number and correct source citations in **6/6** answers.

CI reruns retrieval using recorded vectors and scores recorded answers against the returned page order. It fails on per-case score drops, evidence reorderings or a mismatched pipeline. This small test checks numeric presence and citation targets. It cannot detect live model drift or prove that every claim is grounded.

Run `python -m benchmarks.regression --fresh` to compare new Modal embeddings and Gemini answers with the baseline. This uses provider credentials and may consume credits. For a deliberate release change, run again with `--fresh --capture`, review each answer, ranking and citation, then replace both files in `benchmarks/golden/` with the corresponding `baseline.candidate.json` and `vectors.candidate.npz` renamed to remove `.candidate`. Rerun the offline check before committing.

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
