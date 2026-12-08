"""Unit tests for FastAPI RBAC, QueryCache integration, async upload, and page serving."""

import io
from unittest.mock import patch
from PIL import Image
import pypdfium2 as pdfium
from fastapi.testclient import TestClient

from src.cache import query_cache
from src.main import app


client = TestClient(app)


def _make_sample_pdf_bytes() -> bytes:
    doc = pdfium.PdfDocument.new()
    doc.new_page(612, 792)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_rbac_documents_filtering():
    with patch("src.main.vector_store.list_documents", return_value=[{"doc_id": "d1", "doc_name": "q3.pdf", "department_id": "finance", "total_pages": 10}]) as mock_list:
        res = client.get("/api/documents", headers={"X-Role": "finance"})
        assert res.status_code == 200
        assert res.json()["allowed_department_ids"] == ["finance"]
        mock_list.assert_called_with(allowed_department_ids=["finance"])

        res_exec = client.get("/api/documents?role=executive")
        assert res_exec.status_code == 200
        assert res_exec.json()["allowed_department_ids"] == ["finance", "legal", "executive"]
        mock_list.assert_called_with(allowed_department_ids=["finance", "legal", "executive"])

        res_bad = client.get("/api/documents", headers={"X-Role": "intern"})
        assert res_bad.status_code == 403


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
            headers={"X-Role": "legal"},
            json={"query": "What is gross profit?", "department_id": "finance"},
        )
        assert res_forbid.status_code == 403

        # 2. First query -> Cache MISS
        res1 = client.post(
            "/api/query",
            headers={"X-Role": "finance"},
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
            headers={"X-Role": "finance"},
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
         patch("src.main.vector_store.upsert_pages") as mock_upsert:
        res = client.post(
            "/api/upload",
            headers={"X-Role": "finance"},
            data={"department_id": "finance"},
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        )
        assert res.status_code == 202
        job_data = res.json()
        job_id = job_data["job_id"]

        # BackgroundTasks runs synchronously inside TestClient
        job_res = client.get(f"/api/jobs/{job_id}")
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

    with patch("src.main.storage_service.get_page_bytes", return_value=jpeg_bytes):
        res = client.get("/api/pages/doc-1/1")
        assert res.status_code == 200
        assert res.headers["content-type"].startswith("image/jpeg")
        assert res.content.startswith(b"\xff\xd8\xff")
