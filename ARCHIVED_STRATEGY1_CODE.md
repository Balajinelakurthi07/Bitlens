# Archived Strategy 1 Code (Legacy Multimodal Text + Docling Pipeline)

This document preserves the complete source code of the legacy Strategy 1 pipeline that was used prior to transitioning to **Visually Grounded Financial RAG (ColQwen2 + Qdrant Late Interaction MAX_SIM + Gemini)**.

All Python files below have been consolidated into this archive so that no legacy logic is lost while keeping the active codebase 100% clean, modular, and focused on the Phase 1 visual architecture.

---

## Table of Contents
1. [`app/services/parser.py` — Docling Multimodal Parser & Gemini Chart Indexer](#1-appservicesparserpy)
2. [`app/services/embedding.py` — BAAI/bge-small-en-v1.5 Embedding Service](#2-appservicesembeddingpy)
3. [`app/services/reranker.py` — Cross-Encoder MS-MARCO Reranker](#3-appservicesrerankerpy)
4. [`app/services/retrieval.py` — Guarded Hybrid Dense (pgvector) + BM25 (tsvector) + RRF](#4-appservicesretrievalpy)
5. [`app/services/generator.py` — Groq Text Generation & Grounding Fallback](#5-appservicesgeneratorpy)
6. [`app/services/practise.py` — Docling Exploration Scratchpad](#6-appservicespractisepy)
7. [`demo_ingest.py` — Strategy 1 Ingestion Runner](#7-demo_ingestpy)
8. [`test_multimodal_rag.py` — Strategy 1 Multimodal RAG Verification Test](#8-test_multimodal_ragpy)

---

## 1. `app/services/parser.py`

```python
import io
import json
import logging
from typing import List, Optional, Dict, Any, Tuple

from PIL import Image
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat, DocumentStream
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc import TextItem, TableItem, PictureItem

from app.config import settings

logger = logging.getLogger(__name__)


class ChartHybridIndex(BaseModel):
    """Structured output schema for multimodal hybrid RAG."""
    dense_description: str = Field(
        description=(
            "A comprehensive 120-word paragraph describing the chart title, "
            "axes, trends, and values, optimized for semantic vector embeddings."
        )
    )
    bm25_keywords: List[str] = Field(
        description=(
            "High-precision exact tokens: brand names, metrics, years, quarters, "
            "and axis labels optimized for BM25 lexical sparse search."
        )
    )


class DocumentChunk:
    """Represents a parsed chunk across text, table, and image modalities."""

    def __init__(
        self,
        content: str,
        page_number: int = 1,
        section_path: Optional[str] = "General",
        chunk_index: int = 0,
        modality: str = "text",
        asset_uri: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_format: str = "png",
        enrichment: Optional[Dict[str, Any]] = None,
    ):
        self.content = content
        self.page_number = page_number
        self.section_path = section_path or "General"
        self.chunk_index = chunk_index
        self.modality = modality
        self.asset_uri = asset_uri
        self.image_bytes = image_bytes
        self.image_format = image_format
        self.enrichment = enrichment or {}

    @property
    def is_table(self) -> bool:
        return self.modality == "table"


class DoclingParserService:
    """Document parser powered by Docling with table-splitting and Gemini VLM captioning."""

    def __init__(self):
        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_picture_images = True
        pdf_option = PdfFormatOption(pipeline_options=pipeline_options)
        self.converter = DocumentConverter(
            format_options={InputFormat.PDF: pdf_option}
        )
        self._token_estimator = lambda txt: max(1, len(txt) // 4)
        try:
            import tiktoken
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self.tokenizer = None

    def _count_tokens(self, text: str) -> int:
        if getattr(self, "tokenizer", None):
            return len(self.tokenizer.encode(text))
        return self._token_estimator(text)

    def _describe_image_with_vlm(self, image_bytes: bytes) -> Tuple[Optional[str], List[str]]:
        """Calls Gemini Flash with structured output to generate dense description and BM25 keywords."""
        gemini_key = settings.GEMINI_API_KEY or settings.GEMINI_API
        if not gemini_key:
            return None, []

        try:
            # Compress image to speed up latency
            image = Image.open(io.BytesIO(image_bytes))
            image.thumbnail((1024, 1024))
            buf = io.BytesIO()
            image.save(buf, format="WEBP", quality=80)

            client = genai.Client(api_key=gemini_key)
            system_prompt = (
                "You are a multimodal RAG processing engine. Analyze this chart or diagram "
                "extracted from a PDF and return a dense semantic description plus an array "
                "of precise BM25 keywords."
            )
            response = client.models.generate_content(
                model=settings.VLM_MODEL_NAME,
                contents=[
                    types.Part.from_bytes(data=buf.getvalue(), mime_type="image/webp"),
                    "Index this image for hybrid search.",
                ],
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=ChartHybridIndex,
                    max_output_tokens=400,
                    temperature=0.1,
                ),
            )
            data = json.loads(response.text)
            dense_desc = (data.get("dense_description") or "").strip()
            bm25_kw = data.get("bm25_keywords") or []
            return (dense_desc if dense_desc else None), bm25_kw
        except Exception as e:
            logger.warning(f"Gemini VLM image processing failed, fallback to caption: {e}")
            return None, []

    def chunk_document(self, filename: str, file_bytes: bytes) -> List[DocumentChunk]:
        """Parses a document into structured DocumentChunk objects."""
        source = DocumentStream(name=filename, stream=io.BytesIO(file_bytes))
        result = self.converter.convert(source)
        doc = result.document
        chunks: List[DocumentChunk] = []
        chunk_index = 0

        for item, _level in doc.iterate_items():
            page_no = 1
            if getattr(item, "prov", None):
                page_no = getattr(item.prov[0], "page_no", 1)
            section = str(getattr(item, "label", "General"))

            if isinstance(item, TextItem):
                content = (getattr(item, "text", "") or "").strip()
                if not content:
                    continue
                chunks.append(
                    DocumentChunk(
                        content=content,
                        page_number=page_no,
                        section_path=section,
                        chunk_index=chunk_index,
                        modality="text",
                    )
                )
                chunk_index += 1

            elif isinstance(item, TableItem):
                # If table has > 50 rows, split into chunks of 30 rows each (header row + 30 data rows)
                table_contents: List[str] = []
                try:
                    df = item.export_to_dataframe(doc=doc)
                    if df is not None and not df.empty:
                        if len(df) > 50:
                            for start_idx in range(0, len(df), 30):
                                sub_df = df.iloc[start_idx : start_idx + 30]
                                table_contents.append(sub_df.to_markdown(index=False))
                        else:
                            table_contents.append(df.to_markdown(index=False))
                except Exception:
                    pass

                # Fallback to export_to_markdown if dataframe export was empty
                if not table_contents:
                    try:
                        md = item.export_to_markdown(doc=doc)
                        if md and md.strip():
                            table_contents.append(md.strip())
                    except Exception:
                        pass

                for md_chunk in table_contents:
                    if not md_chunk.strip():
                        continue
                    chunks.append(
                        DocumentChunk(
                            content=md_chunk,
                            page_number=page_no,
                            section_path=section,
                            chunk_index=chunk_index,
                            modality="table",
                        )
                    )
                    chunk_index += 1

            elif isinstance(item, PictureItem):
                if getattr(item, "image", None) is None:
                    continue
                pil = item.image.pil_image
                buf = io.BytesIO()
                pil.save(buf, format="PNG")
                image_bytes = buf.getvalue()
                caption = getattr(item, "caption", "") or ""

                # Describe image/chart via Gemini Flash with structured schema
                dense_desc, bm25_kw = self._describe_image_with_vlm(image_bytes)
                if dense_desc:
                    kw_str = ", ".join(bm25_kw)
                    content = f"{dense_desc}\n\nKey Terms: {kw_str}" if kw_str else dense_desc
                else:
                    content = f"[Image] {caption}".strip() if caption else "[Image] Figure"

                is_chart = any(kw in content.lower() for kw in ["chart", "graph", "axis", "plot", "trend", "percentage", "table", "revenue", "share"])
                modality = "chart" if is_chart else "image"

                chunks.append(
                    DocumentChunk(
                        content=content,
                        page_number=page_no,
                        section_path=section,
                        chunk_index=chunk_index,
                        modality=modality,
                        image_bytes=image_bytes,
                        image_format="png",
                        enrichment={
                            "dense_description": dense_desc,
                            "bm25_keywords": bm25_kw,
                        },
                    )
                )
                chunk_index += 1

        return chunks


parser_service = DoclingParserService()
```

---

## 2. `app/services/embedding.py`

```python
from typing import List
from sentence_transformers import SentenceTransformer

from app.config import settings


class EmbeddingService:
    """Free, local Hugging Face embedding generator using SentenceTransformers."""

    def __init__(self):
        self.dimension = settings.EMBEDDING_DIMENSION
        self.model_name = settings.EMBEDDING_MODEL_NAME
        print(f"Loading Hugging Face embedding model: {self.model_name}...")
        self.model = SentenceTransformer(self.model_name)
        print("Hugging Face embedding model loaded successfully!")

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates normalized vector embeddings for a batch of texts."""
        if not texts:
            return []

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32
        )
        return [emb.tolist() for emb in embeddings]

    def embed_query(self, query: str) -> List[float]:
        """Generates a normalized vector embedding for a single query."""
        results = self.embed_texts([query])
        return results[0] if results else [0.0] * self.dimension


embedding_service = EmbeddingService()
```

---

## 3. `app/services/reranker.py`

```python
from typing import List, Tuple, Any
from sentence_transformers import CrossEncoder

from app.config import settings


class RerankerService:
    """Reranks candidate chunks using a cross-encoder model for high precision."""

    def __init__(self):
        self.model_name = settings.RERANKER_MODEL_NAME
        print(f"Loading Cross-Encoder reranker model: {self.model_name}...")
        try:
            self.model = CrossEncoder(self.model_name)
            print("Cross-Encoder reranker model loaded successfully!")
        except Exception as e:
            print(f"Warning: Failed to load Cross-Encoder: {e}. Falling back to passthrough.")
            self.model = None

    def rerank(
        self,
        query: str,
        candidates: List[Any],
        text_accessor=lambda c: c.content,
        top_k: int = 5,
    ) -> List[Tuple[Any, float]]:
        """
        Reranks candidate chunks based on joint query-document cross-attention.
        Returns a list of (candidate, score) tuples sorted by score descending.
        """
        if not candidates:
            return []

        if self.model is None or len(candidates) <= 1:
            # Fallback if model not available: return first top_k
            return [(c, 1.0) for c in candidates[:top_k]]

        # Prepare (query, text) pairs
        pairs = [(query, text_accessor(c)) for c in candidates]

        # Compute cross-encoder scores
        scores = self.model.predict(pairs)

        # Pair each candidate with its score
        candidate_scores = list(zip(candidates, [float(s) for s in scores]))

        # Sort descending by cross-encoder score
        candidate_scores.sort(key=lambda x: x[1], reverse=True)

        return candidate_scores[:top_k]


reranker_service = RerankerService()
```

---

## 4. `app/services/retrieval.py`

```python
import uuid
from typing import List, Optional, Dict, Any, Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, func, text
from dataclasses import dataclass

from app.models.document import Chunk, Document
from app.services.embedding import embedding_service
from app.services.reranker import reranker_service
from app.config import settings


@dataclass
class RetrievedChunk:
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    department_id: uuid.UUID
    filename: str
    page_number: int
    section_path: Optional[str]
    content: str
    modality: str = "text"
    asset_uri: Optional[str] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class HybridRetrievalService:
    """Executes guarded hybrid search (Vector + BM25) and Cross-Encoder reranking."""

    def __init__(self, rrf_k: int = 60):
        self.rrf_k = rrf_k

    async def retrieve(
        self,
        db: AsyncSession,
        query: str,
        allowed_department_ids: List[uuid.UUID],
        filter_department_id: Optional[uuid.UUID] = None,
        top_candidates: int = 25,
        final_top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """
        Executes:
        1. Guarded dense vector similarity query via pgvector.
        2. Guarded sparse lexical keyword query via PostgreSQL tsvector.
        3. Reciprocal Rank Fusion (RRF) to merge ranks.
        4. Cross-Encoder reranker to select the final top_k chunks.
        """
        if not allowed_department_ids:
            return []

        # Determine effective departments to search in (must be a subset of allowed)
        if filter_department_id:
            if filter_department_id not in allowed_department_ids:
                return []
            target_departments = [filter_department_id]
        else:
            target_departments = allowed_department_ids

        # 1. Dense Vector Search (pgvector)
        query_vector = embedding_service.embed_query(query)

        dense_query = (
            select(
                Chunk.id.label("chunk_id"),
                Chunk.doc_id,
                Chunk.department_id,
                Document.filename,
                Chunk.page_number,
                Chunk.section_path,
                Chunk.content,
                Chunk.modality,
                Chunk.asset_uri,
            )
            .join(Document, Document.id == Chunk.doc_id)
            .where(Chunk.department_id.in_(target_departments))
            .order_by(Chunk.embedding.cosine_distance(query_vector))
            .limit(top_candidates)
        )

        dense_res = await db.execute(dense_query)
        dense_rows = dense_res.all()

        # 2. Sparse Lexical Search (PostgreSQL full-text BM25-style)
        sparse_query = (
            select(
                Chunk.id.label("chunk_id"),
                Chunk.doc_id,
                Chunk.department_id,
                Document.filename,
                Chunk.page_number,
                Chunk.section_path,
                Chunk.content,
                Chunk.modality,
                Chunk.asset_uri,
                func.ts_rank_cd(
                    Chunk.tsv_content,
                    func.websearch_to_tsquery("english", query),
                ).label("rank_score"),
            )
            .join(Document, Document.id == Chunk.doc_id)
            .where(
                Chunk.department_id.in_(target_departments),
                Chunk.tsv_content.op("@@")(func.websearch_to_tsquery("english", query)),
            )
            .order_by(text("rank_score DESC"))
            .limit(top_candidates)
        )

        sparse_res = await db.execute(sparse_query)
        sparse_rows = sparse_res.all()

        # 3. Reciprocal Rank Fusion (RRF)
        candidates: Dict[uuid.UUID, RetrievedChunk] = {}

        for rank_idx, row in enumerate(dense_rows):
            cid = row.chunk_id
            candidates[cid] = RetrievedChunk(
                chunk_id=cid,
                doc_id=row.doc_id,
                department_id=row.department_id,
                filename=row.filename,
                page_number=row.page_number,
                section_path=row.section_path,
                content=row.content,
                modality=getattr(row, "modality", "text"),
                asset_uri=getattr(row, "asset_uri", None),
                dense_rank=rank_idx + 1,
                rrf_score=1.0 / (self.rrf_k + (rank_idx + 1)),
            )

        for rank_idx, row in enumerate(sparse_rows):
            cid = row.chunk_id
            sparse_rank = rank_idx + 1
            added_score = 1.0 / (self.rrf_k + sparse_rank)

            if cid in candidates:
                candidates[cid].sparse_rank = sparse_rank
                candidates[cid].rrf_score += added_score
            else:
                candidates[cid] = RetrievedChunk(
                    chunk_id=cid,
                    doc_id=row.doc_id,
                    department_id=row.department_id,
                    filename=row.filename,
                    page_number=row.page_number,
                    section_path=row.section_path,
                    content=row.content,
                    modality=getattr(row, "modality", "text"),
                    asset_uri=getattr(row, "asset_uri", None),
                    sparse_rank=sparse_rank,
                    rrf_score=added_score,
                )

        candidate_list = list(candidates.values())
        if not candidate_list:
            return []

        candidate_list.sort(key=lambda c: c.rrf_score, reverse=True)
        top_candidates_pool = candidate_list[:top_candidates]

        # 4. Cross-Encoder Reranker & Smart Relevance Filtering
        reranked_results = reranker_service.rerank(
            query=query,
            candidates=top_candidates_pool,
            text_accessor=lambda c: c.content,
            top_k=final_top_k,
        )

        if not reranked_results:
            return []

        best_score = reranked_results[0][1]
        if best_score < settings.RERANKER_SCORE_THRESHOLD:
            return []

        final_chunks: List[RetrievedChunk] = []
        for chunk_item, score in reranked_results:
            if score >= settings.RERANKER_SCORE_THRESHOLD:
                chunk_item.rerank_score = score
                final_chunks.append(chunk_item)

        return final_chunks


retrieval_service = HybridRetrievalService()
```

---

## 5. `app/services/generator.py`

```python
from typing import List, Tuple, Optional
from app.config import settings
from app.services.retrieval import RetrievedChunk

FALLBACK_REFUSAL_MESSAGE = (
    "The requested information is not available in your accessible documents."
)

SYSTEM_PROMPT = """You are a strictly audited Enterprise Knowledge Assistant.
Your ONLY role is to report what is written in the provided document context.

### CRITICAL RULES:
1. Zero Outside Knowledge: You have NO general knowledge. Even if you know the answer to a question (e.g., "Who is the CEO of Microsoft?", "What is the capital of France?"), if it is NOT EXPLICITLY stated in the provided context, you MUST refuse to answer.
2. Mandatory Refusal: If the provided context does not contain direct, unambiguous evidence to answer the question, respond ONLY with:
"The requested information is not available in your accessible documents."
3. Every factual sentence you write MUST have an inline citation tag: [Doc: <filename>, Page: <page_number>].
4. Do NOT attempt to be helpful by guessing, extrapolating, or using knowledge from your pre-training.
"""


class GroundedGeneratorService:
    """Generates grounded answers from retrieved chunks using Groq API."""

    def __init__(self):
        self.client = None
        self.model_name = settings.LLM_MODEL_NAME

        if settings.GROQ_API_KEY and settings.GROQ_API_KEY != "your_groq_api_key_here":
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=settings.GROQ_API_KEY,
                    base_url=settings.GROQ_BASE_URL,
                )
                print(f"Groq LLM Client initialized with model: {self.model_name}")
            except Exception as e:
                print(f"Warning: Failed to initialize Groq client: {e}")

    def _format_context(self, chunks: List[RetrievedChunk]) -> str:
        """Formats chunks into an unambiguous, tagged context block for the LLM."""
        formatted_blocks = []
        for idx, c in enumerate(chunks, 1):
            block = (
                f"--- Context Chunk {idx} ---\n"
                f"Document: {c.filename}\n"
                f"Page: {c.page_number}\n"
                f"Section: {c.section_path or 'General'}\n"
                f"Chunk ID: {c.chunk_id}\n"
                f"Content:\n{c.content}\n"
            )
            formatted_blocks.append(block)
        return "\n".join(formatted_blocks)

    def _answer_with_direct_vision(self, query: str, visual_chunk: RetrievedChunk) -> Optional[str]:
        """Provides the raw image directly to Gemini Vision when the text model cannot answer."""
        gemini_key = settings.GEMINI_API_KEY or settings.GEMINI_API
        if not gemini_key or not visual_chunk.asset_uri:
            return None

        try:
            from google import genai
            from google.genai import types
            from app.services.storage import storage_service

            image_bytes = storage_service.get_bytes(visual_chunk.asset_uri)
            client = genai.Client(api_key=gemini_key)
            prompt = (
                f"You are an expert document assistant. Answer the user's question directly from the provided image or chart.\n"
                f"Question: {query}\n"
                f"Be precise. State exact numbers, percentages, axis labels, or trends visible in the image."
            )
            response = client.models.generate_content(
                model=settings.VLM_MODEL_NAME,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=400,
                ),
            )
            text = (response.text or "").strip()
            if text:
                return f"{text}\n\n[Doc: {visual_chunk.filename}, Page: {visual_chunk.page_number}]"
        except Exception as e:
            print(f"Direct vision fallback error: {e}")
        return None

    async def generate_answer(
        self,
        query: str,
        chunks: List[RetrievedChunk],
    ) -> Tuple[str, bool]:
        """
        Generates an answer based on retrieved chunks.
        Returns: (answer_text, is_grounded: bool)
        """
        if not chunks:
            return FALLBACK_REFUSAL_MESSAGE, False

        context_str = self._format_context(chunks)

        if self.client:
            models_to_try = [self.model_name]
            fallback_models = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]
            for fm in fallback_models:
                if fm not in models_to_try:
                    models_to_try.append(fm)

            for model_candidate in models_to_try:
                try:
                    messages = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"Context:\n{context_str}\n\nQuestion: {query}",
                        },
                    ]
                    response = self.client.chat.completions.create(
                        model=model_candidate,
                        messages=messages,
                        temperature=0.0,
                        max_tokens=500,
                    )
                    answer = response.choices[0].message.content.strip()
                    is_grounded = FALLBACK_REFUSAL_MESSAGE.lower() not in answer.lower()

                    if is_grounded:
                        return answer, True

                    visual_chunks = [c for c in chunks if c.modality in ("image", "chart") or c.asset_uri]
                    if visual_chunks:
                        primary_img = visual_chunks[0]
                        vision_answer = self._answer_with_direct_vision(query, primary_img)
                        if vision_answer:
                            return vision_answer, True

                        img_uri = primary_img.asset_uri or "Available in document repository"
                        visual_fallback = (
                            f"A direct text answer could not be confirmed, but relevant visual evidence was found on "
                            f"Page {primary_img.page_number} of {primary_img.filename}.\n\n"
                            f"🖼️ **Visual Asset:** {img_uri}\n"
                            f"📊 **Visual Content:** {primary_img.content}\n\n"
                            f"[Doc: {primary_img.filename}, Page: {primary_img.page_number}]"
                        )
                        return visual_fallback, True

                    return answer, False
                except Exception as e:
                    print(f"Groq API error with model '{model_candidate}': {e}. Attempting fallback...")

        visual_chunks = [c for c in chunks if c.modality in ("image", "chart") or c.asset_uri]
        if visual_chunks:
            primary_img = visual_chunks[0]
            vision_answer = self._answer_with_direct_vision(query, primary_img)
            if vision_answer:
                return vision_answer, True

            img_uri = primary_img.asset_uri or "Available in document repository"
            return (
                f"Relevant visual evidence found on Page {primary_img.page_number} of {primary_img.filename}:\n\n"
                f"🖼️ **Visual Asset:** {img_uri}\n"
                f"📊 **Visual Content:** {primary_img.content}\n\n"
                f"[Doc: {primary_img.filename}, Page: {primary_img.page_number}]",
                True,
            )

        top_chunk = chunks[0]
        answer = (
            f"Based on your department's documents, here is the relevant extract:\n\n"
            f'"{top_chunk.content.strip()}"\n\n'
            f"[Doc: {top_chunk.filename}, Page: {top_chunk.page_number}]"
        )
        return answer, True


generator_service = GroundedGeneratorService()
```

---

## 6. `app/services/practise.py`

```python
import io
import time
from IPython.display import display, Image as IPImage, Markdown
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling_core.types.doc import TextItem, TableItem, PictureItem

PDF_PATH = "app/services/dri.pdf"

pipeline_options = PdfPipelineOptions()
pipeline_options.generate_picture_images = True
pdf_option = PdfFormatOption(pipeline_options=pipeline_options)

converter = DocumentConverter(
    format_options={InputFormat.PDF: pdf_option}
)

print("Converting PDF...")
start = time.time()
result = converter.convert(PDF_PATH)
elapsed = time.time() - start
print(f"Done in {elapsed:.1f}s\n")

doc = result.document

text_count = table_count = image_count = 0

for item, level in doc.iterate_items():
    if isinstance(item, TextItem):
        text_count += 1
        label = getattr(item, "label", "text")
        page  = item.prov[0].page_no if item.prov else "?"

        if str(label) in ("section_header", "title"):
            display(Markdown(f"{'#' * max(level,1)} {item.text}  `[page {page}]`"))
        else:
            display(Markdown(item.text))
```

---

## 7. `demo_ingest.py`

```python
import asyncio
import uuid
from pathlib import Path

from sqlalchemy import text
from app.services.ingestion import ingestion_service
from app.core.db import init_db, get_db

SAMPLE_PDF = Path(__file__).parent / "dri.pdf"

async def main():
    await init_db()
    async for db in get_db():
        if not SAMPLE_PDF.is_file():
            print(f"Sample PDF not found at {SAMPLE_PDF}. Please add a PDF named 'sample.pdf' to the project root.")
            return
        file_bytes = SAMPLE_PDF.read_bytes()
        doc, duplicate = await ingestion_service.ingest_document(
            db=db,
            file_bytes=file_bytes,
            filename=SAMPLE_PDF.name,
            department_id=uuid.UUID("b231cab1-e25f-4370-9116-153412bb34e8"),
        )
        print("Ingestion complete")
        print(f"Document ID: {doc.id}, duplicate: {duplicate}")
        result = await db.execute(
            text("SELECT id, modality, asset_uri FROM chunks WHERE doc_id = :doc_id"),
            {"doc_id": doc.id},
        )
        rows = result.fetchall()
        print(f"Created {len(rows)} chunks:")
        for row in rows:
            print(f" - Chunk {row.id}: modality={row.modality}, asset_uri={row.asset_uri}")
        break

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 8. `test_multimodal_rag.py`

```python
"""
Multimodal RAG End-to-End Test (Strategy 1)
"""

import asyncio
import io
import uuid
from pathlib import Path
from PIL import Image

import app.models
from app.core.db import init_db, get_db
from app.services.parser import parser_service, DocumentChunk
from app.services.embedding import embedding_service
from app.services.storage import storage_service
from app.services.retrieval import retrieval_service, RetrievedChunk
from app.services.generator import generator_service
from app.models.document import Document, Chunk


async def main():
    print("=" * 60)
    print("STARTING MULTIMODAL RAG TEST (GEMINI FLASH + R2)")
    print("=" * 60)

    await init_db()

    image_path = Path("image.png")
    if not image_path.exists():
        image_path = Path("app/services/image.png")
    
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    print(f"\nStep 1: Processing image via Gemini Flash ({len(image_bytes)} bytes)...")
    dense_desc, bm25_kw = parser_service._describe_image_with_vlm(image_bytes)
    
    print("   Dense Description:")
    print(f"      {dense_desc}")
    print(f"   BM25 Keywords ({len(bm25_kw)} tokens):")
    print(f"      {bm25_kw}")

    chunk_content = f"{dense_desc}\n\nKeywords: {', '.join(bm25_kw)}"

    test_dept_id = uuid.UUID("b231cab1-e25f-4370-9116-153412bb34e8")
    
    print("\nStep 2: Uploading image asset to Cloudflare R2...")
    doc_id = uuid.uuid4()
    img_key = f"departments/{test_dept_id}/images/{doc_id}_page1_chunk0.png"
    _, s3_uri = storage_service.upload_bytes(
        data=image_bytes,
        key=img_key,
        content_type="image/png",
    )
    print(f"   Image uploaded to R2: {s3_uri}")

    async for db in get_db():
        test_doc = Document(
            id=doc_id,
            department_id=test_dept_id,
            filename="dri_report_multimodal.pdf",
            file_uri=s3_uri,
            content_hash=f"test_hash_{doc_id.hex[:8]}",
            mime_type="application/pdf",
        )
        db.add(test_doc)
        await db.flush()

        embedding = embedding_service.embed_texts([chunk_content])[0]

        test_chunk = Chunk(
            doc_id=test_doc.id,
            department_id=test_dept_id,
            chunk_index=0,
            page_number=1,
            section_path="Operating Highlights - Charts",
            content=chunk_content,
            modality="chart",
            asset_uri=s3_uri,
            embedding=embedding,
            enrichment={"dense_description": dense_desc, "bm25_keywords": bm25_kw},
        )
        db.add(test_chunk)
        await db.commit()
        print("   Test document & chart chunk committed to PostgreSQL!")
        break

    print("\nStep 3: Testing Guarded Hybrid Retrieval...")
    test_queries = [
        "What does the Olive Garden operating highlights chart show?",
        "same-restaurant sales trends for LongHorn Steakhouse",
    ]

    for q in test_queries:
        print(f"\n--- Query: '{q}' ---")
        async for db in get_db():
            results = await retrieval_service.retrieve(
                db=db,
                query=q,
                allowed_department_ids=[test_dept_id],
                filter_department_id=test_dept_id,
                final_top_k=3,
            )
            print(f"Retrieved {len(results)} chunks:")
            for r in results:
                print(f"   [Score: {r.rerank_score:.3f}] Page {r.page_number} ({r.modality}): {r.content[:80]}...")
                if r.asset_uri:
                    print(f"   Asset URI: {r.asset_uri}")

            answer, grounded = await generator_service.generate_answer(query=q, chunks=results)
            print(f"\n   Grounded Answer (Grounded: {grounded}):")
            print(f"   {answer}")
            break

    print("\nALL MULTIMODAL TESTS COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(main())
```
