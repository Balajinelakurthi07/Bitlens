# BitLens system architecture

[![BitLens system architecture](runtime.png)](runtime.png)

[Runtime](runtime.png) · [Request trace](trace.png) · [Release quality](quality.png) · [Project structure](../README.md#project-structure) · [Research citation](../README.md#references--citations)

The [README](../README.md#architecture) shows all three diagrams. To regenerate them with Chrome and the web dependencies installed, run `node diagrams.mjs` from `web/`.

## 1. Offline indexing

The server derives access from a signed session and checks the SHA-256 of the upload within the selected department. New pages are rendered, saved and encoded. Qdrant holds the multivectors and document metadata. Neon holds accounts, the revision registry and pending upload bytes. Publishing a revision changes the eligible catalog fingerprint used for cache lookups.

## 2. Online retrieval and synthesis

Fast checks the answer cache. Verified bypasses it and checks every draft. Qdrant applies department and optional document filters before scoring. The retriever selects matches, expands adjacent context and loads the original images. The streaming endpoint sends source metadata, generated text and completion metrics as newline-delimited JSON. Fast can run an audit after streaming. Verified streams progress only until a decision is available.

## 3. Module-by-Module Code Pointers

| Module | Responsibility | Key Implementation Details |
| --- | --- | --- |
| `src/main.py` | FastAPI app & RBAC | Enforces signed department permissions (`finance`, `legal`, `executive`), serves the Vite build, handles non-blocking `202 Accepted` PDF uploads using a PostgreSQL queue on Render, exposes `GET /api/jobs/{job_id}`, `GET /api/documents`, `POST /api/query`, `POST /api/query/stream`, and `GET /api/pages/{doc_id}/{page_num}`. |
| `src/durable.py` | Upload recovery | Commits the job before the 202 response. One session lock serializes drains. A replacement worker can reclaim an interrupted job. |
| `src/cache.py` | Answer cache | Redis on Render. The local fallback uses `QueryCache` (LRU + 1-hour TTL) keyed by `(role, department_id, doc_id, normalized_query)` with `threading.RLock`, `stats()`, and automatic invalidation on new document indexing. |
| `src/modal_encoder.py` | Serverless GPU inference | Runs `vidore/colqwen2.5-v0.2` on `["L4", "A10G", "L40S", "T4"]` with `enable_memory_snapshot=True`, persistent Hugging Face volume cache, `bfloat16`/`float16` precision, and `attention_mask` padding stripping. |
| `src/encoder.py` | Encoder client & fallback | Serializes `PIL.Image` pages into JPEG bytes in `24`-page RPC chunks (`batch_size=8`) and automatically falls back to local Apple Silicon `MPS` or `CPU` if Modal is unreachable. |
| `src/vector_store.py` | Multi-vector DB & quantization | Configures Qdrant with `MultiVectorComparator.MAX_SIM`, `hnsw_config(m=0)`, `on_disk=True` (`FP32`), `BinaryQuantization(always_ram=True)`, `UUID5` idempotent upserts, and pre-filtered `department_id` ACLs. |
| `src/retriever.py` | Retrieval & table expansion | Keys candidates by `(doc_id, page_num)` to prevent cross-document collisions, prioritizes `(p_num + 1, p_num - 1)` for forward-spilling tables, and sorts pages in ascending order. |
| `src/generator.py` | Grounded VLM synthesis | Sends labeled images to Gemini. Streaming uses source IDs such as `[S1]` to disambiguate repeated page numbers across documents. |
| `src/judge.py` | VLM-as-a-Judge auditor | Performs deterministic `[Page X]` bounds checks + zero-temp JSON rubric scoring (`visual_faithfulness`, `citation_precision`, `answer_correctness`, `PASS`/`FAIL`) against retrieved page screenshots. |
| `web/src/main.tsx` | React + TypeScript | Guided browser-only report, authenticated uploads, streamed Markdown and document-aware citations. |

---

## 4. Engineering trade-offs

- **Binary quantization.** The remote index oversamples candidates by 8× before rescoring with original vectors. The 1-bit representation is 32× smaller per component than FP32. See [benchmark measurements](../benchmarks/BENCHMARK_REPORT.md) for retrieval quality.
- **Multivectors.** Qdrant uses MaxSim with HNSW disabled for the page vectors. This avoids maintaining a graph for every visual patch.
- **Context.** The default budget is four pages for one report and up to six for multi-document retrieval. Direct matches take priority over adjacent pages.

## 5. Answer evaluation

The evaluator checks citation bounds and asks a vision model to rate faithfulness and citation precision. It can also score correctness when given a reference answer. Fast uses the score as a diagnostic. Verified requires perfect faithfulness and citation scores, with one revision allowed before abstaining. See [the policy](../src/verification.py) and [timings](../README.md#measured-latency). Readers can inspect the cited images themselves.

Run offline on FinanceBench or live against Qdrant Cloud via `benchmarks/eval_llm_judge.py`.

---

## 6. References

- **ColPali: Efficient Document Retrieval with Vision Language Models** — Manuel Faysse, Hugues Sibille, Tony Wu, Bilel Omrani, Gautier Viaud, Céline Hudelot, Pierre Colombo (*ICLR 2025*, [arXiv:2407.01449](https://arxiv.org/abs/2407.01449)).
