"""Unit tests for VLM-as-a-Judge evaluator (src/judge.py)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from PIL import Image

from src.judge import VLMJudge


def _make_page(page_num: int) -> dict:
    return {
        "doc_id": "doc1",
        "doc_name": "report.pdf",
        "page_num": page_num,
        "image": Image.new("RGB", (64, 64), color="white"),
    }


def test_judge_pass_with_valid_citations():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({
            "visual_faithfulness": 5,
            "citation_precision": 5,
            "answer_correctness": 5,
            "rationale": "Exact match with visible table on Page 5.",
        })
    )

    j = VLMJudge()
    j.client = mock_client

    res = j.evaluate(
        query="What was Q3 operating profit?",
        answer="Operating profit was KRW 107.4T [Page 5].",
        retrieved_pages=[_make_page(5)],
        reference_answer="KRW 107.4T",
    )

    assert res["verdict"] == "PASS"
    assert res["passed"] is True
    assert res["overall_score"] == 5.0
    assert res["citation_check"]["citations_in_bounds"] is True


def test_judge_fails_when_citation_out_of_bounds():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps({
            "visual_faithfulness": 5,
            "citation_precision": 4,
            "answer_correctness": None,
            "rationale": "Claims look accurate.",
        })
    )

    j = VLMJudge()
    j.client = mock_client

    # Page 99 is NOT in retrieved_pages ([5])
    res = j.evaluate(
        query="What was Q3 operating profit?",
        answer="Operating profit was KRW 107.4T [Page 99].",
        retrieved_pages=[_make_page(5)],
    )

    assert res["citation_check"]["citations_in_bounds"] is False
    assert res["citation_check"]["invalid_citations"] == [99]
    assert res["verdict"] == "FAIL"
    assert res["passed"] is False


def test_judge_batch_aggregation():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        SimpleNamespace(text=json.dumps({"visual_faithfulness": 5, "citation_precision": 5, "answer_correctness": 4, "rationale": "Good."})),
        SimpleNamespace(text=json.dumps({"visual_faithfulness": 2, "citation_precision": 3, "answer_correctness": 2, "rationale": "Hallucinated number."})),
    ]

    j = VLMJudge()
    j.client = mock_client

    summary = j.evaluate_batch([
        {"query": "Q1", "answer": "A1 [Page 1]", "retrieved_pages": [_make_page(1)], "reference_answer": "A1"},
        {"query": "Q2", "answer": "A2 [Page 2]", "retrieved_pages": [_make_page(2)], "reference_answer": "A2"},
    ])

    assert summary["total"] == 2
    assert summary["pass_rate"] == 0.5
    assert summary["mean_visual_faithfulness"] == 3.5
    assert summary["mean_citation_precision"] == 4.0
    assert summary["mean_answer_correctness"] == 3.0
