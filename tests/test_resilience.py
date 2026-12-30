import os
import subprocess
import sys
from threading import Event
from unittest.mock import Mock, patch

import pytest
from src import durable, gemini, runtime


class Failure(Exception):
    def __init__(self, code):
        self.code = code


def test_retry_backoff_and_budget():
    with patch("src.gemini.time.sleep") as pause:
        call = Mock(side_effect=[Failure(503), Failure(429), "ok"])
        assert gemini.retry(call) == "ok"
        assert call.call_count == 3
        delays = [c.args[0] for c in pause.call_args_list]
        assert 1 <= delays[0] <= 1.5 and 2 <= delays[1] <= 2.5
        for code, count in [(400, 1), (401, 1), (503, 3)]:
            call = Mock(side_effect=Failure(code))
            with pytest.raises(Failure):
                gemini.retry(call)
            assert call.call_count == count


def test_retry_before_stream_but_never_after_output():
    def partial():
        yield "first"
        raise Failure(503)

    def unavailable():
        raise Failure(503)
        yield

    call = Mock(side_effect=[unavailable(), partial()])
    with patch("src.gemini.time.sleep"):
        stream = gemini.retry(call, stream=True)
        assert next(stream) == "first"
        with pytest.raises(Failure):
            next(stream)
        assert call.call_count == 2


def test_render_requires_explicit_secret():
    env = dict(os.environ, RENDER="true", SECRET_KEY="")
    result = subprocess.run([sys.executable, "-c", "import src.config"], env=env, capture_output=True)
    assert result.returncode and b"persistent SECRET_KEY" in result.stderr


@pytest.mark.skipif(os.getenv("BITLENS_PG_TEST") != "1", reason="Requires disposable local Postgres")
def test_process_death_and_durable_upload(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from src import main
    from src.storage import StorageService
    from src.vector_store import QdrantVectorStore
    from tests.test_versions import policy

    url = "postgresql://postgres:localtest@127.0.0.1:15439/postgres"
    monkeypatch.setattr(runtime, "REGISTRY", url)
    monkeypatch.setattr(runtime, "DURABLE", True)
    store = QdrantVectorStore(url=None, path=str(tmp_path / "qdrant"))
    storage = StorageService.__new__(StorageService)
    storage.local_dir, storage.s3_client = tmp_path / "pages", None
    monkeypatch.setattr(main, "vector_store", store)
    monkeypatch.setattr(main, "storage_service", storage)
    monkeypatch.setattr(main.encoder, "encode_images", lambda *args, **kwargs: [[[0.2]*128]])
    runtime.migrate()
    durable.initialize()
    auth = {"Authorization": "Bearer " + main._create_token(dict(
        id="qa", full_name="QA", email="qa@example.org", role_title="qa", department_id="finance"))}
    # Hold back lifespan startup to simulate a service exiting just after returning 202.
    client = TestClient(main.app)
    pdf = policy(18)
    def upload():
        res = client.post("/api/upload", headers=auth, files={"file": ("p.pdf", pdf, "application/pdf")})
        assert res.status_code == 202
        return res.json()
    first = upload()
    job = first["job_id"]
    assert upload()["joined"]
    # Kill a real subprocess after it claims the job, without cleanup.
    code = """import os, threading
from src import durable
def crash(*args):
    os._exit(78)
durable.drain(crash, threading.Event())
"""
    child = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, REGISTRY_DATABASE_URL=url))
    assert child.returncode == 78
    with TestClient(main.app) as resumed:
        assert resumed.get("/api/health").json()["ingestion"] == "postgres"
        for _ in range(100):
            state = resumed.get("/api/jobs/"+job, headers=auth).json()
            if state["stage"] in ("ready", "failed"):
                break
            Event().wait(.05)
        assert state["stage"] == "ready", state
    with durable.cursor() as cur:
        cur.execute("SELECT attempts,payload IS NULL FROM bl_uploads WHERE job_id=%s", (job,))
        assert cur.fetchone() == (2, True)
    store.client.close()


def test_sdk_transient_http_response():
    """Verify SDK error mapping and exact HTTP attempt count without calling Google."""
    import json
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread
    from google.genai import types

    attempts = []

    class FakeGemini(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            attempts.append(self.path)
            if len(attempts) < 3:
                self.send_response(503)
                data = {"error": {"code": 503, "message": "busy", "status": "UNAVAILABLE"}}
            else:
                self.send_response(200)
                data = {"candidates": [{"content": {"parts": [{"text": "recovered"}]}}]}
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), FakeGemini) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        with patch.dict(os.environ, {"GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{server.server_port}"}):
            with gemini.client("test-only") as sdk:
                assert "127.0.0.1" in sdk._api_client._http_options.base_url
                result = gemini.retry(sdk.models.generate_content, model="gemini-2.5-flash",
                                      contents="check", config=types.GenerateContentConfig())
        server.shutdown()
    assert result.text == "recovered"
    assert len(attempts) == 3
