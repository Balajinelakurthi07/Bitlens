"""Sequential local HTTP comparison with real Gemini and recorded visual vectors."""

import os
import tempfile
import json
import time
import threading
import socket
from unittest.mock import patch

import httpx
import uvicorn
import numpy as np
from benchmarks.golden.fixtures import CASES, ROOT, pages
from benchmarks.regression import score


def run(folder):
    for key in (
        "DATABASE_URL",
        "REGISTRY_DATABASE_URL",
        "REDIS_URL",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "INGEST_QUEUE",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "S3_ENDPOINT_URL",
        "R2_ENDPOINT_URL",
        "AWS_ACCESS_KEY_ID",
        "R2_ACCESS_KEY_ID",
    ):
        os.environ[key] = ""
    os.environ.update(
        QDRANT_PATH=folder + "/q",
        LOCAL_STORAGE_DIR=folder + "/pages",
        QDRANT_COLLECTION="latency",
        LANGSMITH_TRACING="false",
    )
    from src import main
    from src.config import settings

    if not settings.gemini_key:
        raise RuntimeError("Configure Gemini before running this benchmark")
    vectors = np.load(ROOT / "vectors.npz", allow_pickle=False)
    storage = main.storage_service.local_dir / "report"
    storage.mkdir(parents=True)
    queries = {}
    for i, image in enumerate(pages()):
        image.save(storage / f"page_{i+1}.jpg", quality=95)
        main.vector_store.upsert_pages(
            [
                dict(
                    doc_id="report",
                    doc_name="North Quay.pdf",
                    department_id="finance",
                    page_num=i + 1,
                    total_pages=len(CASES),
                    multivector=vectors[f"p{i}"].astype(float).tolist(),
                )
            ]
        )
        queries[CASES[i]["question"]] = vectors[f"q{i}"].astype(float).tolist()
    token = main._create_token(
        dict(
            id="bench", full_name="QA", email="qa@example.org", role_title="QA", department_id="finance"
        )
    )
    catalog = {"report": {"doc_id": "report", "doc_name": "North Quay.pdf"}}
    server = uvicorn.Server(uvicorn.Config(main.app, log_level="error"))
    with socket.socket() as sock, patch.object(
        main.encoder, "encode_query", side_effect=queries.get
    ), patch.object(main.workflow, "plan", return_value=((catalog, None), "bench")):
        sock.bind(("127.0.0.1", 0))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("Test server failed")
            time.sleep(0.05)
        try:
            with httpx.Client(
                base_url=f"http://127.0.0.1:{sock.getsockname()[1]}",
                headers={"Authorization": "Bearer " + token},
                timeout=180,
                trust_env=False,
            ) as client:
                for i, case in enumerate(CASES):
                    if i + 1 < int(os.getenv("START_CASE", "1")):
                        continue
                    if i and i + 1 > int(os.getenv("START_CASE", "1")):
                        time.sleep(15)  # Space pairs to reduce free-tier throttling.
                    for mode in (["fast", "verified"] if i % 2 == 0 else ["verified", "fast"]):
                        data = dict(
                            query=case["question"], mode=mode, doc_id="report", top_k=5, audit=False
                        )
                        start = time.perf_counter()
                        first = None
                        text = ""
                        with client.stream("POST", "/api/query/stream", json=data) as response:
                            response.raise_for_status()
                            for ev in map(json.loads, response.iter_lines()):
                                ms = round((time.perf_counter() - start) * 1000)
                                if ev["type"] == "sources":
                                    context = [p["page_num"] for p in ev["pages"]]
                                if ev["type"] == "delta":
                                    first = first or ms
                                    text += ev["text"]
                                if ev["type"] == "error":
                                    raise RuntimeError("Stream failed")
                                if ev["type"] == "done":
                                    checks = score(case, i + 1, [], context, text)
                                    print(
                                        json.dumps(
                                            dict(
                                                case=i + 1,
                                                mode=mode,
                                                first_ms=first,
                                                total_ms=ms,
                                                model=ev["pipeline"]["model"],
                                                verification=ev.get("verification"),
                                                number=checks["expected_number"],
                                                citation=checks["citation_target"],
                                            )
                                        ),
                                        flush=True,
                                    )
        finally:
            server.should_exit = True
            thread.join(5)
            main.vector_store.client.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        run(folder)
