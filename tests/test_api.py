"""Unit tests for FastAPI RBAC, QueryCache integration, async upload, and page serving."""

import io
from unittest.mock import patch
from PIL import Image
import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from src.cache import query_cache
from src.main import app, _create_token


client = TestClient(app)


def auth(role="finance"):
    user = dict(id="test", email="test@example.org", full_name="Test User",
                role_title="Test", department_id=role)
    return {"Authorization": "Bearer " + _create_token(user)}



def _make_sample_pdf_bytes() -> bytes:
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_rbac_documents_filtering():
    with patch("src.main.vector_store.list_documents", return_value=[{"doc_id": "d1", "doc_name": "q3.pdf", "department_id": "finance", "total_pages": 10}]) as mock_list:
        res = client.get("/api/documents", headers=auth())
        assert res.status_code == 200
        assert res.json()["allowed_department_ids"] == ["finance"]
        mock_list.assert_called_with(allowed_department_ids=["finance"])

        res_exec = client.get("/api/documents", headers=auth("executive"))
        assert res_exec.status_code == 200
        assert res_exec.json()["allowed_department_ids"] == ["finance", "legal", "executive"]
        mock_list.assert_called_with(allowed_department_ids=["finance", "legal", "executive"])

        res_bad = client.get("/api/documents", headers={"X-Role": "intern"})
        assert res_bad.status_code == 401


def test_query_rbac_and_cache_hit_miss():
    query_cache.clear()
    dummy_img = Image.new("RGB", (64, 64), color="white")

    with patch("src.main.retriever.retrieve") as mock_retrieve, \
         patch("src.main.generator.generate_answer") as mock_gen:
        mock_retrieve.return_value = [
            {
                "doc_id": "doc-fin-1",
                "doc_name": "10q.pdf",
                "department_id": "finance",
                "page_num": 8,
                "total_pages": 40,
                "score": 21.5,
                "is_matched": True,
                "image": dummy_img,
            }
        ]
        mock_gen.return_value = {
            "answer": "Gross profit was $734M [Page 8].",
            "cited_pages": [8],
            "model": "gemini-2.5-flash",
        }

        # 1. Forbidden cross-department query
        res_forbid = client.post(
            "/api/query",
            headers=auth("legal"),
            json={"query": "What is gross profit?", "department_id": "finance"},
        )
        assert res_forbid.status_code == 403

        # 2. First query -> Cache MISS
        res1 = client.post(
            "/api/query",
            headers=auth(),
            json={"query": "What is gross profit?"},
        )
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["cache_hit"] is False
        assert body1["cited_pages"] == [8]
        assert body1["retrieved_pages"][0]["image_url"] == "/api/pages/doc-fin-1/8"
        assert mock_retrieve.call_count == 1
        assert mock_gen.call_count == 1

        # 3. Second identical query -> Cache HIT (<10ms, no retriever/generator call)
        res2 = client.post(
            "/api/query",
            headers=auth(),
            json={"query": "  what is GROSS profit? "},
        )
        assert res2.status_code == 200
        body2 = res2.json()
        assert body2["cache_hit"] is True
        assert body2["total_ms"] < 50.0
        assert mock_retrieve.call_count == 1
        assert mock_gen.call_count == 1


def test_async_upload_returns_202_and_completes_job():
    pdf_bytes = _make_sample_pdf_bytes()

    with patch("src.main.storage_service.upload_page", return_value="/tmp/page_1.jpg"), \
         patch("src.main.encoder.encode_images", return_value=[[[0.1] * 128]]), \
         patch("src.main.vector_store.find_pdf", return_value=None), \
         patch("src.main.vector_store.publish_pdf"), \
         patch("src.main.vector_store.upsert_pages") as mock_upsert:
        res = client.post(
            "/api/upload",
            headers=auth(),
            data={"department_id": "finance"},
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        )
        assert res.status_code == 202
        job_data = res.json()
        job_id = job_data["job_id"]

        # BackgroundTasks runs synchronously inside TestClient
        job_res = client.get(f"/api/jobs/{job_id}", headers=auth())
        assert job_res.status_code == 200
        status_body = job_res.json()
        assert status_body["stage"] == "ready"
        assert status_body["total_pages"] == 1
        assert status_body["doc_name"] == "sample.pdf"
        assert mock_upsert.call_count == 1


def test_page_image_endpoint():
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color="white").save(buf, format="JPEG")
    jpeg_bytes = buf.getvalue()

    with patch("src.main.storage_service.get_page_bytes", return_value=jpeg_bytes), patch(
        "src.main.vector_store.list_documents", return_value=[dict(doc_id="doc-1", total_pages=1)]
    ):
        res = client.get("/api/pages/doc-1/1", headers=auth())
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("image/jpeg")
        assert res.content.startswith(b"\xff\xd8\xff")


def test_auth_signup_login_me_and_strict_rbac():
    # 1. Sign up a new Legal user (Neon unavailable -> automatic in-memory fallback)
    with patch.multiple("src.main.settings", DATABASE_URL=None, SIGNUP_INVITE="invite", SIGNUP_DEPARTMENT="legal"):
        signup_res = client.post(
            "/api/auth/signup",
            json={
                "full_name": "Alex Mercer",
                "email": "alex.mercer@enterprise.ai",
                "password": "StrongPassword123",
                "invite": "invite", "department_id": "executive",
            },
        )
        assert signup_res.status_code == 201
        signup_data = signup_res.json()
        token = signup_data["token"]
        assert signup_data["user"]["department_id"] == "legal"
        assert signup_data["user"]["allowed_department_ids"] == ["legal"]
        assert '["legal"]' in signup_data["user"]["qdrant_acl_filter"]

        # 2. Login with created credentials
        login_res = client.post(
            "/api/auth/login",
            json={"email": "alex.mercer@enterprise.ai", "password": "StrongPassword123"},
        )
        assert login_res.status_code == 200
        assert login_res.json()["user"]["email"] == "alex.mercer@enterprise.ai"

        # 3. Demo login
        demo_res = client.post("/api/auth/login", json={"demo_role": "finance"})
        assert demo_res.status_code == 400

        # 4. /api/auth/me with Bearer token
        me_res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me_res.status_code == 200
        assert me_res.json()["department_id"] == "legal"
        assert me_res.json()["allowed_department_ids"] == ["legal"]

        # 5. /api/documents returns only authorized documents
        def fake_list_docs(allowed_department_ids=None):
            all_docs = [
                {"doc_id": "d-fin", "doc_name": "Apple_10K.pdf", "department_id": "finance", "total_pages": 10},
                {"doc_id": "d-leg", "doc_name": "Merger_Review.pdf", "department_id": "legal", "total_pages": 22},
            ]
            if allowed_department_ids is None:
                return all_docs
            return [d for d in all_docs if d["department_id"] in allowed_department_ids]

        with patch("src.main.vector_store.list_documents", side_effect=fake_list_docs):
            docs_res = client.get("/api/documents", headers={"Authorization": f"Bearer {token}"})
            assert docs_res.status_code == 200
            docs_body = docs_res.json()
            assert [d["doc_id"] for d in docs_body["authorized_documents"]] == ["d-leg"]
            assert docs_body["restricted_documents"] == []

        # 6. /api/query enforces legal ACL and returns active_acl == "LEGAL"
        query_cache.clear()
        with patch("src.main.retriever.retrieve", return_value=[]):
            q_res = client.post(
                "/api/query",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": "Any pending litigation?"},
            )
            assert q_res.status_code == 200
            assert q_res.json()["active_acl"] == "LEGAL"
            assert q_res.json()["allowed_department_ids"] == ["legal"]


def test_qdrant_upsert_pages_batches_large_uploads():
    from unittest.mock import MagicMock
    from src.vector_store import QdrantVectorStore

    store = QdrantVectorStore.__new__(QdrantVectorStore)
    store.collection_name = "test_col"
    store.vector_name = "colqwen"
    store.client = MagicMock()

    records = [
        {
            "doc_id": "doc-big",
            "doc_name": "big.pdf",
            "department_id": "finance",
            "page_num": idx + 1,
            "total_pages": 20,
            "multivector": [[0.1] * 128],
            "image_url": f"/tmp/p{idx + 1}.jpg",
        }
        for idx in range(20)
    ]

    store.upsert_pages(records, batch_size=8)
    assert store.client.upsert.call_count == 3
    counts = [len(call.kwargs["points"]) for call in store.client.upsert.call_args_list]
    assert counts == [8, 8, 4]


def test_truncated_response_is_not_cached():
    query_cache.clear()
    dummy_img = Image.new("RGB", (64, 64), color="white")

    with patch("src.main.retriever.retrieve") as mock_retrieve, \
         patch("src.main.generator.generate_answer") as mock_gen:
        mock_retrieve.return_value = [
            {
                "doc_id": "doc-fin-1",
                "doc_name": "10q.pdf",
                "department_id": "finance",
                "page_num": 5,
                "total_pages": 20,
                "score": 19.0,
                "is_matched": True,
                "image": dummy_img,
            }
        ]
        mock_gen.return_value = {
            "answer": "Truncated output...",
            "cited_pages": [],
            "model": "gemini-2.5-flash",
            "finish_reason": "MAX_TOKENS",
        }

        res1 = client.post("/api/query", headers=auth(), json={"query": "Compare Q3"})
        assert res1.status_code == 200
        assert res1.json()["finish_reason"] == "MAX_TOKENS"
        assert query_cache.stats()["size"] == 0

        res2 = client.post("/api/query", headers=auth(), json={"query": "Compare Q3"})
        assert res2.status_code == 200
        assert res2.json()["cache_hit"] is False
        assert mock_gen.call_count == 2


def test_live_query_schedules_judge_audit():
    query_cache.clear()
    dummy_img = Image.new("RGB", (64, 64), color="white")

    with patch("src.main.retriever.retrieve") as mock_retrieve, \
         patch("src.main.generator.generate_answer") as mock_gen, \
         patch("src.main.judge.evaluate") as mock_judge:
        mock_retrieve.return_value = [
            {
                "doc_id": "doc-fin-1",
                "doc_name": "10q.pdf",
                "department_id": "finance",
                "page_num": 5,
                "total_pages": 20,
                "score": 19.0,
                "is_matched": True,
                "image": dummy_img,
            }
        ]
        mock_gen.return_value = {
            "answer": "Revenue was $10B [Page 5].",
            "cited_pages": [5],
            "model": "gemini-3.5-flash-lite",
            "finish_reason": "STOP",
        }
        mock_judge.return_value = {
            "visual_faithfulness": 5,
            "citation_precision": 5,
            "answer_correctness": None,
            "overall_score": 5.0,
            "verdict": "PASS",
            "passed": True,
            "rationale": "Verified on Page 5.",
            "citation_check": {"citations_in_bounds": True},
        }

        res = client.post("/api/query", headers=auth(), json={"query": "What was revenue?"})
        assert res.status_code == 200
        audit_id = res.json()["audit_id"]
        assert audit_id is not None

        audit_res = client.get(f"/api/audits/{audit_id}", headers=auth())
        assert audit_res.status_code == 200
        audit_body = audit_res.json()
        assert audit_body["status"] == "done"
        assert audit_body["verdict"] == "PASS"
        assert audit_body["overall_score"] == 5.0


def test_guest_isolated():
    for path in ["documents?role=executive", "pages/doc/1", "jobs/id", "audits/id", "auth/me"]:
        assert client.get("/api/" + path, headers={"X-Role": "executive"}).status_code == 401
    assert client.post("/api/query/stream", json={"query": "test"}).status_code == 401
    with patch("src.main.vector_store.list_documents", return_value=[]):
        assert client.get("/api/pages/hidden/1", headers=auth()).status_code == 404
    assert client.post("/api/auth/signup", json=dict(
        email="alex@example.org", password="foobar", full_name="Alex")).status_code == 403


def test_stream_sources_chunks_audit_and_cache():
    import json
    query_cache.clear()
    pages = [dict(doc_id=name, page_num=8, total_pages=9, doc_name=name) for name in ("A", "B")]

    def run():
        res = client.post("/api/query/stream", headers=auth(), json={"query": "Revenue?"})
        return [json.loads(line) for line in res.text.splitlines()]

    with patch("src.main.retriever.retrieve", return_value=pages) as retrieve, patch(
        "src.main.generator.stream_answer", return_value=iter(["10M [S", "2]"])
    ), patch("src.main.judge.evaluate", return_value={"verdict": "PASS"}) as judge:
        events = run()
        assert [e["type"] for e in events] == ["status", "sources", "delta", "delta", "done"]
        assert events[1]["pages"][1]["doc_id"] == "B"
        assert judge.call_args.kwargs["answer"] == "10M [Page 2]"
        assert run()[-1]["cached"]
        assert retrieve.call_count == 1
        assert client.get("/api/audits/" + events[-1]["audit_id"], headers=auth("legal")).status_code == 404


def test_stream_partial_never_cached():
    query_cache.clear()

    def broken():
        yield "partial"
        raise RuntimeError("private diagnostic")

    with patch("src.main.retriever.retrieve", return_value=[dict(page_num=1)]), patch(
        "src.main.generator.stream_answer", return_value=broken()
    ):
        res = client.post("/api/query/stream", headers=auth(), json={"query": "Revenue?"})
        assert "partial" in res.text and "error" in res.text
        assert "private diagnostic" not in res.text
        assert query_cache.stats()["size"] == 0


def test_sdk_stream_keeps_source_ids_and_stops_on_truncation():
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import pytest
    from google.genai import types
    from src.generator import generator

    page = dict(page_num=8, image=Image.new("RGB", (24, 24)), doc_name="example.pdf")
    sdk = MagicMock()
    with patch.object(generator, "client", sdk):
        for reason in [types.FinishReason.STOP, types.FinishReason.MAX_TOKENS]:
            sdk.models.generate_content_stream.return_value = iter([
                SimpleNamespace(text="Test ", candidates=[]),
                SimpleNamespace(text="[S2]", candidates=[SimpleNamespace(finish_reason=reason)]),
            ])
            stream = generator.stream_answer("Revenue?", [page, page])
            if reason == types.FinishReason.STOP:
                assert "".join(stream) == "Test [S2]"
                assert "Source S2" in sdk.models.generate_content_stream.call_args.kwargs["contents"][2]
            else:
                with pytest.raises(RuntimeError):
                    list(stream)
        assert sdk.models.generate_content_stream.call_count == 2


def test_identical_pdf_skips_render_and_embedding_even_when_renamed(tmp_path):
    from src.vector_store import QdrantVectorStore
    from src.pdf_processor import pdf_processor

    store = QdrantVectorStore(url=None, path=str(tmp_path))
    raw = _make_sample_pdf_bytes()

    def upload(name, data=raw, role="finance"):
        res = client.post("/api/upload", headers=auth(role),
                          files={"file": (name, data, "application/pdf")})
        assert res.status_code == 202
        return client.get("/api/jobs/" + res.json()["job_id"], headers=auth(role)).json()

    with patch("src.main.vector_store", store), patch(
        "src.main.storage_service.upload_page", return_value="url"
    ), patch("src.main.encoder.encode_images", return_value=[[[0.1] * 128]]) as encode, patch(
        "src.main.pdf_processor.rasterize_pdf", wraps=pdf_processor.rasterize_pdf
    ) as render:
        first = upload("first.pdf")
        assert first["stage"] == "ready"
        again = upload("rename.pdf")
        assert again["duplicate"] and again["doc_id"] == first["doc_id"]
        assert render.call_count == encode.call_count == 1
        assert upload("first.pdf", role="legal")["doc_id"] != first["doc_id"]
        assert upload("first.pdf", raw + b"\n% revision")["doc_id"] != first["doc_id"]
        assert encode.call_count == 3
        assert len(store.list_documents(["finance"])) == 2
        assert len(store.list_documents(["legal"])) == 1
    store.client.close()


def test_concurrent_duplicate_shares_job_and_failure_allows_retry():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    raw = _make_sample_pdf_bytes()
    started, release = Event(), Event()

    def delayed(*args):
        started.set()
        assert release.wait(10)
        return None

    def upload():
        return client.post("/api/upload", headers=auth(),
                           files={"file": ("same.pdf", raw, "application/pdf")}).json()

    with patch("src.main.vector_store.find_pdf", side_effect=delayed), patch(
        "src.main.storage_service.upload_page", return_value="url"
    ), patch("src.main.encoder.encode_images", side_effect=[RuntimeError(), [[[0.1] * 128]]]) as encode, patch(
        "src.main.vector_store.upsert_pages"
    ), patch("src.main.vector_store.publish_pdf"), ThreadPoolExecutor(1) as pool:
        first = pool.submit(upload)
        try:
            assert started.wait(5)
            second = upload()
            assert second["joined"]
        finally:
            release.set()
        assert first.result()["job_id"] == second["job_id"]
        retry = upload()
        assert retry["job_id"] != second["job_id"]
        assert retry["doc_id"] == second["doc_id"]
        assert client.get("/api/jobs/" + retry["job_id"], headers=auth()).json()["stage"] == "ready"
        assert encode.call_count == 2


def test_pending_and_archived_pages_are_not_retrieved(tmp_path):
    from src.vector_store import QdrantVectorStore
    store = QdrantVectorStore(url=None, path=str(tmp_path))
    vector = [[0.1] * 128]
    record = dict(doc_id="report", page_num=1, total_pages=1, department_id="finance",
                  pdf_sha256="a" * 64, multivector=vector)
    try:
        store.upsert_pages([record])
        assert store.list_documents(["finance"]) == []
        assert store.find_pdf("finance", record["pdf_sha256"]) is None
        assert not store.search(vector, allowed_department_ids=["finance"])
        store.publish_pdf("report", "finance", record["pdf_sha256"])
        assert len(store.search(vector, allowed_department_ids=["finance"])) == 1
        points, _ = store.client.scroll(store.collection_name)
        store.client.set_payload(store.collection_name, {"ingestion_state": "duplicate"},
                                 points=[points[0].id])
        assert not store.search(vector, allowed_department_ids=["finance"])
        assert not store.list_documents(["finance"])
        assert not store.find_pdf("finance", record["pdf_sha256"])
    finally:
        store.client.close()
