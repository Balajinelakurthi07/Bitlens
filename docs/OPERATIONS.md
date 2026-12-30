# Running and verifying BitLens

## Choose a deployment

For local development leave the shared runtime settings unset. One FastAPI process uses an in-memory cache, background tasks and published Qdrant payloads. The guided demo stays independent of the authenticated pipeline.

### Free Render deployment

Install requirements-prod.txt. Set SECRET_KEY once in Render using Generate and preserve it across deploys. Changing this value invalidates existing sessions. Render startup refuses an absent key. Use Redis for the cache, audit state and limits. The upload queue uses a direct PostgreSQL session connection, shared Qdrant and shared R2 or a shared page directory. Set a persistent SECRET_KEY and DATABASE_URL for accounts. Keep one set of services per deployment.

1. Stop old writers. Back up the Qdrant collection, registry and pages. Set REGISTRY_DATABASE_URL to a direct PostgreSQL URL. Session advisory locks require session affinity. Do not use a transaction pooler.
2. Run `python -m src.runtime` to create the table and import published metadata. Compare the resulting document counts by department with the original collection before enabling traffic. Repeat after interrupted publication with writers paused. Investigate conflicts before resuming.
3. Set REDIS_URL to the internal endpoint. Leave INGEST_QUEUE unset or use postgres. Start the web service. It creates bl_uploads with the configured registry role. Check that /api/health reports postgres.
4. A single worker thread drains pending jobs on startup and submission. A session advisory lock prevents overlapping drains. No polling connection is held while idle. A sleeping service resumes work on wake. A stopped worker requires a restart.
5. A 202 response follows a committed job. The queue caps pending PDF bytes at 64 MiB total with a 32 MiB per-file limit. Treat the database and backups as sensitive. Completion or failure clears the current payload column. Status expires after 24 hours and old rows are pruned on the next drain. PostgreSQL backups can retain older versions.
6. Interrupted jobs replay from the beginning with deterministic page IDs. After three interrupted claims the next drain fails the job. Normal processing errors require resubmission. The browser resumes polling the last active upload in the same tab. Drain the queue before changing modes.

### Optional separate RQ deployment

Use a dedicated persistent Redis with no eviction for this variant. Configure the same registry and page storage on the API and worker. Set REDIS_URL and INGEST_QUEUE=rq on both services. Start the worker from the repository root with the command below. Export REDIS_URL into the shell before starting RQ.
Start the API using the existing Docker command or uvicorn. Confirm an upload reaches ready and a second request hits the cache before adding replicas. Drain queued jobs before switching modes.

```sh
rq worker --url "$REDIS_URL" --serializer json bitlens
uvicorn src.main:app --host 0.0.0.0 --port 7860
```

PostgreSQL serializes writers for each department and file hash or series. The unique date constraint protects publication. Readers use the registry after Qdrant acknowledges page visibility. The systems do **not** share a transaction. An interrupted write may leave unreferenced pages. Retry the same bytes to repair missing metadata. Keep registry reads enabled until reconciliation finishes.

In RQ mode Redis holds answer and embedding data for one hour, job and audit records for 24 hours, and queued PDF bytes encoded as JSON-compatible base64. Treat Redis as sensitive storage. Restrict access, encrypt traffic and plan capacity for the 32 MiB upload limit plus base64 overhead. Queue wait TTL is one hour and job timeout is 30 minutes. Failed RQ payloads can persist for one hour. Re-submit failed uploads manually. The judge runs as a FastAPI background task and can be interrupted by restarts. Redis failure affects requests that rely on it.

The Redis limits are 60 questions and 10 uploads per user per fixed minute window, and 20 authentication attempts per client address. The cache statistics endpoint counts resident answers including expired generations awaiting TTL cleanup.

## Handling Gemini failures

Generation, streaming and judging share a 45-second per-request SDK timeout. Retryable failures include transport errors, 408, 429, 500, 502, 503 and 504. BitLens allows three attempts per model with waits of one and two seconds plus up to half a second of jitter. The SDK has a single attempt per call. A missing model (404) can select a fallback. Streaming retries stop once the first provider chunk arrives. A judge failure can leave the answer available with a skipped evaluation. Look for `gemini.retry` spans.

## Investigate a wrong answer

Read X-Trace-ID from the query response headers. Search the API and worker logs for that ID. Configure LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY and LANGFUSE_BASE_URL to export spans. Keep LangSmith tracing disabled for private data. The Langfuse integration records IDs, dates, stage durations, cache hits, source pages, model usage when available, out-of-range citations and judge scores. It excludes the prompt, answer and page images. Review access and retention for logs separately.

Check whether the expected revision was eligible, whether retrieval returned its page and whether the answer cited that source. A valid source number alone cannot establish factual correctness. A cache hit skips generation. The cached audit belongs to the original request.

## Compare policies

Select a report effective on the primary date. Open **Compare dates**, choose the other date and ask a question. The comparison follows the same series across both dates. With all reports selected each date searches the full authorized catalog. The API accepts the following body on either query route.

```json
{"query":"What changed in annual leave?","as_of":"2026-02-01","compare_to":"2025-02-01","audit":true}
```

LangGraph runs two date-filtered searches in parallel. A missing result with eligible documents gets one wider retry. Missing evidence on either side stops synthesis. The LangChain Core prompt template asks for both dates. Source IDs are one-based positions in the returned evidence list. This checks presence, not semantic relevance.

## Reproduce the local checks

Use a disposable workstation environment with Docker and Python 3.12. Install requirements.txt, build the frontend and run the commands from the repository root. Use fresh services with the listed ports free. The local script writes synthetic records and starts its own API on loopback port 17861.

```sh
python -m pytest -q
npm --prefix web ci
npm --prefix web run build
docker run -d --name bl-redis-qa -p 127.0.0.1:16389:6379 redis:7-alpine
docker run -d --name bl-pg-qa -e POSTGRES_PASSWORD=localtest -p 127.0.0.1:15439:5432 postgres:16-alpine
docker run -d --name bl-vector-qa -p 127.0.0.1:16333:6333 qdrant/qdrant:v1.16.3
# Wait until PostgreSQL, Qdrant and Redis are ready.
BITLENS_PG_TEST=1 python -m pytest -q
PYTHONPATH=. python tests/stack_smoke.py
# With Chrome installed and the Vite server running on port 5188
URL=http://127.0.0.1:5188/ npm --prefix web test
```

## Local verification record

| Check | Observed outcome |
| --- | --- |
| [Python suite](../tests/) | 42 passed with BITLENS_PG_TEST=1. Includes 2025, 2027 and backfilled 2026 PDFs, failure recovery and date boundaries. |
| [Separate Uvicorn and RQ processes](../tests/stack_smoke.py) | Queued upload completed after API shutdown. Two workers processing identical bytes returned one duplicate. |
| Shared retrieval and caching | Two expected revisions returned in order. A restarted API served the second comparison from Redis. Shared quota returned HTTP 429. |
| [Langfuse SDK](../tests/test_runtime.py) | Local OTLP receiver decoded a shared trace ID across stages, with no test question or answer in the export. |
| [Browser](../web/smoke.mjs) | Production build passed. Chrome at 1440 and 390 px passed history, date conflict, comparison request, progress and citation checks with API fixtures. |

The local tests use deterministic embeddings and generation. They establish routing, isolation and lifecycle behavior. They do not measure GPU latency, factual accuracy, production throughput, hosted Langfuse delivery or cloud recovery.
