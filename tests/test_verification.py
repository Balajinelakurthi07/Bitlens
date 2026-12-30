"""Exercise both transports with deterministic private drafts and judge outcomes."""

import json
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from src import main

PASS = dict(passed=True, visual_faithfulness=5, citation_precision=5)
FAIL = dict(PASS, citation_precision=4, rationale="Unsupported figure")
PAGE = dict(doc_id="doc", page_num=2, doc_name="A")


@pytest.fixture
def service():
    main.query_cache.clear()
    token = main._create_token(
        dict(
            id="modes", full_name="QA", email="qa@example.org", role_title="QA", department_id="finance"
        )
    )
    client = TestClient(main.app, headers={"Authorization": "Bearer " + token})
    with patch.object(main.workflow, "plan", return_value=({}, "test")), patch.object(
        main.workflow, "search", return_value=[PAGE]
    ) as search, patch.object(main.generator, "stream_answer") as generate, patch.object(
        main.judge, "evaluate"
    ) as judge:
        yield client, search, generate, judge
    main.query_cache.clear()


def request(client, stream=True, **overrides):
    body = dict(query="Revenue?", mode="verified", audit=False)
    body.update(overrides)
    res = client.post("/api/query" + ("/stream" if stream else ""), json=body)
    assert res.status_code == 200
    if not stream:
        return res.json(), res.text
    events = [json.loads(line) for line in res.text.splitlines()]
    assert events[-1]["type"] == "done"
    return events[-1], res.text


@pytest.mark.parametrize("stream", [True, False])
def test_retry_only_emits_passed_answer(service, stream):
    client, _, gen, judge = service
    gen.side_effect = [["PRIVATE [S1]"], ["Correct [S1]"]]
    judge.side_effect = [FAIL, PASS]
    result, raw = request(client, stream)
    assert "PRIVATE" not in raw and "Correct" in raw
    assert result["verification"]["attempts"] == 2
    assert result["verification"]["status"] == "passed"
    assert result["pipeline"]["mode"] == "verified"
    if stream:
        assert raw.index("Checking claims") < raw.index("Revising") < raw.index("Correct")
        assert raw.count('"type": "delta"') == 1


@pytest.mark.parametrize(
    "verdict,state", [(FAIL, "abstained"), (TimeoutError(), "unavailable"), ({}, "unavailable")]
)
def test_fail_closed(service, verdict, state):
    client, _, gen, judge = service
    gen.return_value = ["PRIVATE [S1]"]
    if isinstance(verdict, Exception):
        judge.side_effect = verdict
    else:
        judge.return_value = verdict
    result, raw = request(client)
    assert "PRIVATE" not in raw
    assert result["verification"]["status"] == state
    assert gen.call_count == (2 if state == "abstained" else 1)


@pytest.mark.parametrize("citation", ["", "[S0]", "[S2]", "[Page 2]", "[S1] [S99]"])
def test_missing_or_invalid_citations(service, citation):
    client, _, gen, judge = service
    gen.return_value = ["PRIVATE " + citation]
    result, raw = request(client)
    assert "PRIVATE" not in raw and result["verification"]["status"] == "abstained"
    judge.assert_not_called()


def test_no_evidence(service):
    client, search, gen, judge = service
    search.return_value = []
    assert request(client)[0]["verification"]["status"] == "no_evidence"
    gen.assert_not_called()
    judge.assert_not_called()


def test_comparison_needs_both_dates(service):
    client, search, gen, judge = service
    search.return_value = [dict(PAGE, evidence_date=d) for d in ("2025-01-01", "2026-01-01")]
    gen.side_effect = [["PRIVATE [S1]"], ["Both [S1] [S2]"]]
    judge.return_value = PASS
    result, raw = request(client, compare_to="2025-01-01", as_of="2026-01-01")
    assert "PRIVATE" not in raw and result["verification"]["status"] == "passed"
    assert judge.call_count == 1


def test_default_stream_and_cache_isolation(service):
    client, _, gen, judge = service
    gen.side_effect = [["Fast ", "[S1]"], ["Verified [S1]"]]
    judge.return_value = PASS
    body = dict(query="Revenue?", audit=False)
    fast = client.post("/api/query/stream", json=body)
    assert fast.text.count('"type": "delta"') == 2
    assert request(client, mode="fast")[0]["cached"]
    assert "Verified" in request(client)[1]
    assert judge.call_count == 1 and gen.call_count == 2
    assert client.post("/api/query", json=dict(body, mode="unknown")).status_code == 422


def test_malformed_score_never_releases_draft(service):
    from types import SimpleNamespace
    from src.judge import VLMJudge

    client, _, gen, _ = service
    gen.return_value = ["PRIVATE [S1]"]
    evaluator = VLMJudge()
    evaluator.client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda **kwargs: SimpleNamespace(
                text='{"visual_faithfulness":5.9,"citation_precision":5}'
            )
        )
    )
    with patch.object(main.verification, "judge", evaluator):
        result, raw = request(client)
    assert result["verification"]["status"] == "unavailable" and "PRIVATE" not in raw
