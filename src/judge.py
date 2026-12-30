"""VLM-as-a-Judge evaluator for BitLens Visual RAG responses."""

import io
import json
import logging
import re
from typing import Any, Dict, List, Optional
from PIL import Image
from src import gemini
from google.genai import types
from src.config import settings

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an impartial, strict Financial AI Auditor (VLM-as-a-Judge).
You will be given:
1. A user question
2. Retrieved financial document page screenshots (with [Page X] headers)
3. The system's generated answer
4. Optionally, a ground-truth reference answer

Score the generated answer on a 1-5 integer scale (1 = completely wrong/hallucinated, 5 = flawless) across:
- visual_faithfulness: Are ALL numbers, dates, entities, and claims strictly supported by the visible page screenshots? Deduct heavily for any hallucinated or extrapolated number.
- citation_precision: Does every factual claim carry a [Page X] tag pointing to the actual page screenshot where that fact appears?
- answer_correctness: (Only if a ground-truth reference answer is provided; otherwise null) Does the generated answer match the reference answer in numerical accuracy and conclusion?

Return ONLY valid JSON matching this schema:
{
  "visual_faithfulness": <int 1-5>,
  "citation_precision": <int 1-5>,
  "answer_correctness": <int 1-5 or null>,
  "rationale": "<concise 1-2 sentence audit explanation>"
}
"""


class VLMJudge:
    """Evaluates Visual RAG outputs for visual faithfulness, citation precision, and correctness."""

    def __init__(self, model_name: str = settings.GEMINI_MODEL):
        self.model_name = model_name
        self.client = None
        key = settings.gemini_key
        if key:
            try:
                self.client = gemini.client(key)
            except Exception as exc:
                logger.warning(f"Failed to initialize VLMJudge client: {exc}")

    @staticmethod
    def check_citation_bounds(answer: str, retrieved_pages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Deterministic check verifying all [Page X] citations exist in retrieved_pages."""
        cited = sorted(set(int(x) for x in re.findall(r"\[Page\s+(\d+)\]", answer or "", re.IGNORECASE)))
        available = {int(p["page_num"]) for p in retrieved_pages if "page_num" in p}
        invalid_citations = [p for p in cited if p not in available]
        return {
            "cited_pages": cited,
            "available_pages": sorted(available),
            "invalid_citations": invalid_citations,
            "citations_in_bounds": len(invalid_citations) == 0,
        }

    @staticmethod
    def _parse_judge_json(raw_text: str) -> Dict[str, Any]:
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE | re.DOTALL).strip()
        return json.loads(cleaned)

    def evaluate(
        self,
        query: str,
        answer: str,
        retrieved_pages: List[Dict[str, Any]],
        reference_answer: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Scores a single Visual RAG response using deterministic checks + Gemini VLM judge."""
        if not self.client:
            raise RuntimeError("Gemini API key is not configured for VLMJudge.")

        citation_check = self.check_citation_bounds(answer, retrieved_pages)

        contents: List[Any] = []
        for p in retrieved_pages:
            page_num = p.get("page_num", "?")
            doc_name = p.get("doc_name", "Document")
            contents.append(f"--- Document: {doc_name} | Page {page_num} ---")
            pil_img = p.get("image")
            if isinstance(pil_img, Image.Image):
                buf = io.BytesIO()
                pil_img.save(buf, format="JPEG", quality=85)
                contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

        prompt_parts = [
            f"Question: {query}",
            f"Generated Answer:\n{answer}",
        ]
        if reference_answer:
            prompt_parts.append(f"Ground-Truth Reference Answer:\n{reference_answer}")
        contents.append("\n\n".join(prompt_parts))

        response = gemini.retry(self.client.models.generate_content,
            model=self.model_name,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                temperature=0.0,
                max_output_tokens=512,
                response_mime_type="application/json",
            ),
        )

        parsed = self._parse_judge_json(response.text or "{}")
        faithfulness = int(parsed.get("visual_faithfulness", 1))
        citation_prec = int(parsed.get("citation_precision", 1))
        raw_corr = parsed.get("answer_correctness")
        correctness = int(raw_corr) if raw_corr is not None else None

        scores = [faithfulness, citation_prec] + ([correctness] if correctness is not None else [])
        overall = round(sum(scores) / len(scores), 2)

        passed = (
            faithfulness >= 4
            and citation_prec >= 4
            and (correctness is None or correctness >= 4)
            and citation_check["citations_in_bounds"]
        )

        return {
            "visual_faithfulness": faithfulness,
            "citation_precision": citation_prec,
            "answer_correctness": correctness,
            "overall_score": overall,
            "verdict": "PASS" if passed else "FAIL",
            "passed": passed,
            "rationale": parsed.get("rationale", ""),
            "citation_check": citation_check,
            "judge_model": self.model_name,
        }

    def evaluate_batch(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluates a list of {query, answer, retrieved_pages, reference_answer?} dicts."""
        results: List[Dict[str, Any]] = []
        for s in samples:
            verdict = self.evaluate(
                query=s["query"],
                answer=s["answer"],
                retrieved_pages=s["retrieved_pages"],
                reference_answer=s.get("reference_answer"),
            )
            results.append({"query": s["query"], **verdict})

        n = len(results)
        if n == 0:
            return {"total": 0, "pass_rate": 0.0, "results": []}

        corr_scores = [r["answer_correctness"] for r in results if r["answer_correctness"] is not None]
        return {
            "total": n,
            "pass_rate": round(sum(1 for r in results if r["passed"]) / n, 4),
            "mean_visual_faithfulness": round(sum(r["visual_faithfulness"] for r in results) / n, 2),
            "mean_citation_precision": round(sum(r["citation_precision"] for r in results) / n, 2),
            "mean_answer_correctness": round(sum(corr_scores) / len(corr_scores), 2) if corr_scores else None,
            "results": results,
        }


judge = VLMJudge()
