"""Real PDFs, local page storage and embedded Qdrant. No provider calls."""
import io
import json
from unittest.mock import patch

from PIL import Image, ImageDraw
from fastapi.testclient import TestClient

from src.cache import query_cache
from src.main import app, _create_token
from src.storage import StorageService
from src.vector_store import QdrantVectorStore
from src.versions import timeline


def policy(days):
    page = Image.new("RGB", (640, 360), "white")
    ImageDraw.Draw(page).text((25, 90), f"Friendly Analytics | Annual leave: {days} days",
                              fill="black", font_size=22)
    output = io.BytesIO()
    page.save(output, format="PDF")
    return output.getvalue()


def test_three_policies(tmp_path):
    store = QdrantVectorStore(url=None, path=str(tmp_path / "index"))
    storage = StorageService.__new__(StorageService)
    storage.local_dir, storage.s3_client = tmp_path / "pages", None
    client = TestClient(app)
    vector = [[0.2] * 128]  # Equal scores force date filters to do all disambiguation.
    query_cache.clear()

    def headers(dept="finance"):
        return {"Authorization": "Bearer " + _create_token(dict(
            id="test", full_name="Test", email="test@example.org", role_title="Test", department_id=dept))}

    def upload(blob, start, series=None, dept="finance"):
        data = {"valid_from": start}
        if series:
            data["series_id"] = series
        result = client.post("/api/upload", files={"file": ("leave.pdf", blob, "application/pdf")},
                             data=data, headers=headers(dept))
        assert result.status_code == 202, result.text
        return client.get("/api/jobs/" + result.json()["job_id"], headers=headers(dept)).json()

    def ask(when, doc=None, stream=False, compare=None):
        body = dict(query="Annual leave?", compare_to=compare, as_of=when, doc_id=doc, audit=False)
        res = client.post("/api/query" + ("/stream" if stream else ""), headers=headers(), json=body)
        assert len(res.headers["x-trace-id"]) == 32
        assert res.status_code == 200
        if stream:
            return json.loads(res.text.splitlines()[1])["pages"]
        return res.json()["retrieved_pages"]

    with patch.multiple("src.main", vector_store=store, storage_service=storage), patch.multiple(
        "src.retriever", vector_store=store, storage_service=storage
    ), patch("src.main.encoder.encode_images", return_value=[vector]) as encode, patch(
        "src.retriever.encoder.encode_query", return_value=vector
    ), patch("src.main.generator.generate_answer", return_value=dict(
        answer="See [Page 1]", cited_pages=[1], model="test"
    )), patch("src.main.generator.stream_answer", return_value=["See [S1] [S2]"]):
        one, two, three = map(policy, [15, 20, 25])
        first = upload(one, "2025-01-01")
        series = first["series_id"]
        last = upload(three, "2027-01-01", series)
        assert ask("2026-01-01")[0]["doc_id"] == first["doc_id"]
        with patch("src.main.encoder.encode_images", side_effect=RuntimeError("offline")):
            assert upload(two, "2026-01-01", series)["stage"] == "failed"
        assert ask("2026-02-01")[0]["doc_id"] == first["doc_id"]
        middle = upload(two, "2026-01-01", series)
        assert upload(two, "2026-01-01", series)["duplicate"]
        assert upload(policy(30), "2026-01-01", series)["stage"] == "failed"
        assert upload(policy(35), "2028-01-01", series, "legal")["stage"] == "failed"
        assert encode.call_count == 3
        assert ask("2024-12-31") == []
        assert ask("2026-01-01", first["doc_id"]) == []
        for when, version, end in [
            ("2025-12-31", first, "2026-01-01"), ("2026-01-01", middle, "2027-01-01"),
            ("2027-01-01", last, None)]:
            for stream in [False, True]:
                pages = ask(when, stream=stream)
                assert len(pages) == 1
                assert pages[0]["doc_id"] == version["doc_id"]
                assert pages[0]["series_id"] == series and pages[0]["valid_to"] == end
        for streaming in (False, True):
            pair = ask("2026-05-01", middle["doc_id"], streaming, "2025-03-01")
            assert [(p["doc_id"], p["evidence_date"]) for p in pair] == [
                (middle["doc_id"], "2026-05-01"), (first["doc_id"], "2025-03-01")]
            assert ask("2026-05-01", middle["doc_id"], streaming, "2024-03-01") == []
        library = client.get("/api/documents?as_of=2026-04-01", headers=headers()).json()
        assert len(library["history"]) == 3 and len(library["documents"]) == 1
        url = "/api/pages/" + first["doc_id"] + "/1"
        assert client.get(url, headers=headers()).status_code == 200
        assert client.get(url, headers=headers("legal")).status_code == 404
    store.client.close()
    query_cache.clear()


def test_legacy_and_unrelated_documents():
    docs = [dict(doc_id=i, department_id="finance", doc_name="policy.pdf") for i in ["A", "B"]]
    docs.append(dict(docs[0], doc_id="C", series_id="A", valid_from="2026-01-01"))
    assert {d["doc_id"] for d in timeline(docs, "2026-01-01") if d["effective"]} == {"B","C"}
