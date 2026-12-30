"""Disposable loopback services only. Run with PYTHONPATH=. python tests/stack_smoke.py."""
import os
import sys
import time
import uuid
import json
import subprocess
import tempfile
import httpx

if len(sys.argv) == 1:
    os.environ.update(SECRET_KEY=uuid.uuid4().hex, QDRANT_COLLECTION="qa_" + uuid.uuid4().hex,
                      LOCAL_STORAGE_DIR=tempfile.mkdtemp(), REDIS_URL="redis://127.0.0.1:16389/12",
                      REGISTRY_DATABASE_URL="postgresql://postgres:localtest@127.0.0.1:15439/postgres",
                      QDRANT_URL="http://127.0.0.1:16333", INGEST_QUEUE="rq")
for key in ("DATABASE_URL", "QDRANT_API_KEY", "AWS_ACCESS_KEY_ID", "R2_ACCESS_KEY_ID",
            "R2_ENDPOINT_URL", "S3_ENDPOINT_URL", "GEMINI_API_KEY", "GEMINI_API",
            "LANGFUSE_SECRET_KEY", "LANGSMITH_API_KEY"):
    os.environ[key] = ""
os.environ["LANGSMITH_TRACING"] = "false"
assert all("127.0.0.1:" in os.environ[k] for k in ("REDIS_URL", "QDRANT_URL", "REGISTRY_DATABASE_URL"))

from src import main, runtime
from test_versions import policy

main.encoder.encode_images = lambda images, **kw: [[[0.2] * 128] for _ in images]
main.encoder.encode_query = lambda query: [[0.2] * 128]
main.generator.stream_answer = lambda query, pages, **kw: iter(["Evidence [S1]", " and [S2]"])

if sys.argv[1:] == ["api"]:
    import uvicorn
    uvicorn.run(main.app, host="127.0.0.1", port=17861)
elif sys.argv[1:] == ["worker"]:
    from rq import SimpleWorker
    from rq.serializers import JSONSerializer
    SimpleWorker(["bitlens"], connection=runtime.redis_client(), serializer=JSONSerializer).work(burst=True)
else:
    runtime.migrate()
    token = main._create_token(dict(id=uuid.uuid4().hex, department_id="finance",
                                   email="qa@example.org", full_name="QA", role_title="test"))
    cmd = [sys.executable, __file__]
    client = httpx.Client(base_url="http://127.0.0.1:17861", timeout=15,
                          headers={"Authorization": "Bearer " + token})

    def launch():
        process = subprocess.Popen(cmd + ["api"])
        for _ in range(100):
            try:
                if client.get("/api/health").is_success and process.poll() is None:
                    return process
            except httpx.ConnectError:
                pass
            time.sleep(.1)
        process.terminate()
        raise RuntimeError("API did not start")

    def send(blob, when, series=""):
        r = client.post("/api/upload", files={"file": ("policy.pdf", blob, "application/pdf")},
                        data={"valid_from": when, "series_id": series})
        r.raise_for_status()
        return r.json()["job_id"]

    def result(job):
        data = client.get("/api/jobs/" + job).raise_for_status().json()
        assert data["stage"] == "ready", data
        return data

    def compare():
        r = client.post("/api/query/stream", json=dict(query="Compare leave", doc_id=second["doc_id"],
                        as_of="2026-02-01", compare_to="2025-02-01", audit=False))
        r.raise_for_status()
        events = [json.loads(line) for line in r.text.splitlines()]
        assert [p["doc_id"] for p in events[1]["pages"]] == [second["doc_id"], first["doc_id"]], events
        assert events[-1]["type"] == "done"
        return events[-1].get("cached", False)

    api = launch()
    try:
        assert client.get("/").is_success
        job = send(policy(15), "2025-01-01")
        api.terminate()
        api.wait()
        subprocess.run(cmd + ["worker"], check=True)
        api = launch()
        first = result(job)
        blob = policy(20)
        jobs = [send(blob, "2026-01-01", first["series_id"]) for _ in range(2)]
        workers = [subprocess.Popen(cmd + ["worker"]) for _ in jobs]
        assert [w.wait() for w in workers] == [0, 0]
        results = [result(j) for j in jobs]
        assert sum(bool(r.get("duplicate")) for r in results) == 1
        second = results[0]
        assert not compare()
        api.terminate()
        api.wait()
        api = launch()
        assert compare()
        for i in range(58):
            runtime.limit("query", main._decode_token(token)["sub"], 60)
        limited = client.post("/api/query", json={"query": "leave"})
        assert limited.status_code == 429
        print("PASS queued ingestion after API exit, concurrent dedup, two-date retrieval, cache after restart")
    finally:
        api.terminate()
        api.wait()
