import io
import re
import logging
from typing import List, Dict, Any, Optional
from PIL import Image
from google import genai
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


class MultimodalGenerator:
    """Generates grounded financial answers from retrieved page screenshots using Gemini."""

    def __init__(self, model_name: str = settings.GEMINI_MODEL):
        self.model_name = model_name
        self.client = None
        key = settings.gemini_key
        if key:
            try:
                self.client = genai.Client(api_key=key)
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

        # Prepare multimodal contents: system prompt, page images with page labels, and question
        contents: List[Any] = []

        # Add page screenshots with clear page labels
        for p in retrieved_pages:
            page_num = p["page_num"]
            doc_name = p.get("doc_name", "Document")
            contents.append(f"--- Document: {doc_name} | Page {page_num} ---")

            pil_img: Image.Image = p["image"]
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=85)
            contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg"))

        # Add user question
        contents.append(
            f"Based strictly on the pages provided above, answer the following question with inline citations [Page X]:\nQuestion: {query}"
        )

        # Call Gemini (with fallback to VLM_MODEL_NAME if model_name returns 404)
        models_to_try = [self.model_name]
        if settings.VLM_MODEL_NAME not in models_to_try:
            models_to_try.append(settings.VLM_MODEL_NAME)
        models_to_try.append("gemini-2.5-flash-lite")

        last_error = None
        for m in models_to_try:
            try:
                response = self.client.models.generate_content(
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
                    "finish_reason": finish_reason,
                }
            except Exception as e:
                logger.warning(f"Gemini call failed with model '{m}': {e}. Trying fallback...")
                last_error = e

        raise RuntimeError(f"All Gemini generation attempts failed: {last_error}")


generator = MultimodalGenerator()
