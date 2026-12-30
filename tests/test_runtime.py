import gzip
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from fastapi.testclient import TestClient
from src import telemetry, main, workflow


def test_langfuse_loopback_export():
    """Use the real SDK and decode its OTLP payload without a hosted account."""
    from langfuse import Langfuse
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
    from opentelemetry.sdk.trace import TracerProvider
    exported = []

    class Receiver(BaseHTTPRequestHandler):
        def do_POST(self):
            raw = self.rfile.read(int(self.headers["Content-Length"]))
            if self.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            data = ExportTraceServiceRequest.FromString(raw)
            for resource in data.resource_spans:
                for scope in resource.scope_spans:
                    exported.extend(scope.spans)
            self.send_response(200)
            self.end_headers()

    with ThreadingHTTPServer(("127.0.0.1", 0), Receiver) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        lf = Langfuse(public_key="pk-lf-qa", secret_key="local-test",
                      base_url=f"http://127.0.0.1:{server.server_port}", tracer_provider=TracerProvider())
        token = main._create_token(dict(id="qa", full_name="QA", email="qa@example.org",
                                        department_id="finance", role_title="qa"))
        with patch.object(telemetry, "client", return_value=lf), patch.object(
                main.retriever, "retrieve", return_value=[dict(doc_id="A", page_num=1)]), patch.object(
                main.generator, "stream_answer", return_value=iter(["private-answer", " [S2]"])):
            main.query_cache.clear()
            response = TestClient(main.app).post("/api/query/stream",
                headers={"Authorization": "Bearer " + token}, json={"query": "private-question", "audit": False})
            assert '"type": "done"' in response.text
            lf.flush()
        server.shutdown()
    assert {"versions", "cache", "retrieval", "generation.stream", "/api/query/stream"} <= {s.name for s in exported}
    assert {s.trace_id.hex() for s in exported} == {response.headers["x-trace-id"]}
    assert "invalid_citations" in str(exported)
    assert "private-question" not in str(exported) and "private-answer" not in str(exported)


def test_retry_missing_evidence_only():
    from unittest.mock import Mock
    retriever = Mock()
    calls = []

    def fetch(**kwargs):
        doc = kwargs["doc_id"]
        calls.append(doc)
        if doc == "old":
            return []
        return [{"doc_id": doc, "page_num": 1}]

    retriever.retrieve.side_effect = fetch
    body = main.QueryRequest(doc_id="new", as_of="2026-01-01", compare_to="2025-01-01")
    assert workflow.search(retriever, "leave", body, None, ["finance"], ({"new": {}}, {"old": {}})) == []
    assert calls.count("new") == 1 and calls.count("old") == 2
