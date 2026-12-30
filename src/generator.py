import io
import re
import logging
from typing import List, Dict, Any, Optional
from PIL import Image
from src import gemini
from google.genai import types
from src.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an audited Financial Intelligence Assistant.
Your task is to answer the user's question with surgical precision based ONLY on the provided financial document page screenshots.

CRITICAL INSTRUCTIONS:
1. Exact Numerical Fidelity: Read numbers, percentages, currency values, dates, and axis labels directly from the visible tables and charts. Do not guess, round, or extrapolate unless requested.
2. Mandatory Inline Citations: Every factual sentence you write MUST have an inline page citation tag in the format: [Page X] (e.g., "Gross profit was $734M [Page 8].").
3. Chart & Visual Analysis: If answering from a chart, specify the chart title, axis units, trend direction, and exact data points where visible.
4. Cross-Document Comparisons: When comparing multiple companies/documents (even across different currencies such as KRW vs. USD or when one metric is absent on a summary page), present the exact visible metrics side-by-side with [Page X] citations, and ALWAYS include a clear **Conclusion** section comparing scale-invariant metrics (YoY/QoQ growth rates, operating margin %, and net profitability).
5. Refusal Policy: Only if NONE of the provided page images contain relevant information for the question, reply ONLY with:
"The requested information is not available in the provided document pages."
"""


def usage(response):
    details = getattr(response, "usage_metadata", None)
    if not details:
        return None
    return {"input": details.prompt_token_count or 0,
            "output": (details.candidates_token_count or 0) + (getattr(details, "thoughts_token_count", 0) or 0)}


class MultimodalGenerator:
    """Generates grounded financial answers from retrieved page screenshots using Gemini."""

    def __init__(self, model_name: str = settings.GEMINI_MODEL):
        self.model_name = model_name
        self.client = None
        key = settings.gemini_key
        if key:
            try:
                self.client = gemini.client(key)
                logger.info(f"Gemini client initialized with model '{self.model_name}'")
            except Exception as e:
                logger.warning(f"Failed to initialize Gemini client: {e}")

    def generate_answer(
        self,
        query: str,
        retrieved_pages: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Sends retrieved page screenshots and question to Gemini for grounded synthesis.
        """
        if not retrieved_pages:
            return {
                "answer": "The requested information is not available in the provided document pages.",
                "cited_pages": [],
                "model": self.model_name,
                "finish_reason": "STOP",
            }

        if not self.client:
            raise RuntimeError("Gemini API key is not configured. Please set GEMINI_API_KEY in .env.")

        contents = self._contents(query, retrieved_pages)
        # Call Gemini (with fallback to VLM_MODEL_NAME if model_name returns 404)
        models_to_try = [self.model_name]
        if settings.VLM_MODEL_NAME not in models_to_try:
            models_to_try.append(settings.VLM_MODEL_NAME)
        models_to_try.append("gemini-2.5-flash-lite")

        last_error = None
        for m in dict.fromkeys(models_to_try):
            try:
                response = gemini.retry(self.client.models.generate_content,
                    model=m,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        max_output_tokens=4096,
                        media_resolution="MEDIA_RESOLUTION_HIGH",
                        thinking_config=types.ThinkingConfig(thinking_budget=1024),
                    ),
                )
                answer_text = (response.text or "").strip()

                finish_reason = "STOP"
                candidates = getattr(response, "candidates", None) or []
                if candidates:
                    fr = getattr(candidates[0], "finish_reason", None)
                    if fr is not None:
                        finish_reason = str(getattr(fr, "name", fr)).upper()

                # Extract cited page numbers e.g. [Page 8]
                cited_matches = re.findall(r"\[Page\s+(\d+)\]", answer_text, re.IGNORECASE)
                cited_pages = sorted(list(set(int(x) for x in cited_matches)))

                return {
                    "answer": answer_text,
                    "cited_pages": cited_pages,
                    "model": m,
                    "usage": usage(response),
                    "finish_reason": finish_reason,
                }
            except Exception as e:
                if getattr(e, "code", None) != 404:
                    raise
                logger.warning("Model %s unavailable, trying fallback", m)
                last_error = e

        raise RuntimeError(f"All Gemini generation attempts failed: {last_error}")



    @staticmethod
    def _contents(query, retrieved_pages, citation="[Page X]"):
        # Prepare multimodal contents: system prompt, page images with page labels, and question
        contents: List[Any] = []

        # Add page screenshots with clear page labels
        for index, p in enumerate(retrieved_pages, 1):
            page_num = p["page_num"]
            doc_name = p.get("doc_name", "Document")
            period = " | As of " + p["evidence_date"] if p.get("evidence_date") else ""
            contents.append(f"--- Source S{index} | Document: {doc_name} | Page {page_num}{period} ---")

            pil_img: Image.Image = p["image"]
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

        # Add user question
        contents.append(
            f"Based strictly on the pages provided above, answer the following question with inline citations {citation}:\nQuestion: {query}"
        )

        return contents

    def stream_answer(self, query, retrieved_pages, *, metrics=None):
        """Use source IDs so equal page numbers in different reports stay distinct."""
        if not self.client:
            raise RuntimeError("Gemini is not configured")
        contents = self._contents(query, retrieved_pages, "[S1], [S2] etc. using the supplied source IDs")
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT.replace("[Page X]", "[S1]").replace("[Page 8]", "[S2]"),
            max_output_tokens=4096,
            media_resolution="MEDIA_RESOLUTION_HIGH",
        )
        models = dict.fromkeys([self.model_name, settings.VLM_MODEL_NAME, "gemini-2.5-flash-lite"])
        for model in models:
            emitted = False
            complete = False
            try:
                for chunk in gemini.retry(self.client.models.generate_content_stream, stream=True,
                    model=model, contents=contents, config=config
                ):
                    if metrics is not None:
                        metrics["model"] = model
                        if usage(chunk):
                            metrics["usage"] = usage(chunk)
                    if chunk.candidates and chunk.candidates[0].finish_reason:
                        complete = chunk.candidates[0].finish_reason == types.FinishReason.STOP
                    if chunk.text:
                        emitted = True
                        yield chunk.text
                if complete and emitted:
                    return
                if emitted:
                    raise RuntimeError("Incomplete generation")
            except Exception as exc:
                if emitted or getattr(exc, "code", None) != 404:
                    raise
                logger.warning("Stream unavailable for %s", model)
        raise RuntimeError("No streaming model available")


generator = MultimodalGenerator()
