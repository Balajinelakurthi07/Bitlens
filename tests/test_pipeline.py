import json
from unittest.mock import patch
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from src import main
from src.pipeline import load_release, describe
from benchmarks.regression import score, compare


def test_release():
    release = load_release("v1")
    with pytest.raises(ValueError):
        load_release("../v1")
    with pytest.raises(ValueError):
        release.generator = "changed"
    assert f'MODEL_NAME = "{main.RELEASE.encoder}"' in Path("src/modal_encoder.py").read_text()
    def identity(settings):
        return describe(release, settings, top_k=5, stream=True, compare=False, audit=False)["pipeline_id"]
    assert identity(main.settings) != identity(main.settings.model_copy(update={"GEMINI_MODEL":"other"}))


def test_regressions():
    case = dict(value="23")
    correct = score(case, 1, [1, 2], [1, 2], "23% [S1]")
    assert all(correct.values())
    bad = score(case, 1, [2, 1], [1, 2], "-23% [S2] [S9]")
    assert len(compare([bad], [correct])) == 3
    assert not score(case, 1, [], [], "123 [S1]")["expected_number"]


@pytest.mark.parametrize("stream", [True, False])
def test_provenance(stream):
    main.query_cache.clear()
    token = main._create_token(dict(id="version", full_name="Test", email="test@example.org",
                                    role_title="Test", department_id="finance"))
    client = TestClient(main.app)
    def ask():
        r = client.post("/api/query" + ("/stream" if stream else ""),
                        headers={"Authorization": "Bearer " + token},
                        json=dict(query="What is revenue?", audit=False))
        assert r.status_code == 200
        return (json.loads(r.text.splitlines()[-1]) if stream else r.json())["pipeline"]
    def generate(*args, metrics, **kwargs):
        metrics.update(model="fallback", provider_version="exact")
        yield "23 [S1]"
    result = dict(model="fallback", provider_version="exact", answer="23", cited_pages=[1])
    with patch.object(main.workflow,"plan",return_value=({}, "x")), patch.object(
        main.workflow,"search",return_value=[dict(doc_id="doc",page_num=1)]) as search, patch.object(
        main.generator,"stream_answer",side_effect=generate), patch.object(
        main.generator,"generate_answer",return_value=result):
        first = ask()
        assert first["provider_version"] == "exact" and first["model"] == "fallback"
        assert ask() == first and search.call_count == 1
        prompts = main.RELEASE.prompts.model_copy(update={"answer":"new"})
        with patch.object(main,"RELEASE",main.RELEASE.model_copy(update={"prompts":prompts})):
            assert ask()["pipeline_id"] != first["pipeline_id"]
            assert search.call_count == 2
        main.query_cache.clear()
        search.return_value = []
        assert ask()["model"] == "none"
