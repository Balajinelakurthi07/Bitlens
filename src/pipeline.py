import logging
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.pdf_processor import pdf_processor
from src.encoder import encoder
from src.vector_store import vector_store
from src.storage import storage_service
from src.retriever import retriever
from src.generator import generator

logger = logging.getLogger(__name__)


class FinancialVisualRAGPipeline:
    """End-to-end Visual RAG Pipeline: Ingest PDF -> Multi-Vector Index -> Retrieve -> Multimodal Generate."""

    def __init__(self):
        self.pdf_processor = pdf_processor
        self.encoder = encoder
        self.vector_store = vector_store
        self.storage = storage_service
        self.retriever = retriever
        self.generator = generator

    def index_pdf_bytes(
        self,
        pdf_bytes: bytes,
        doc_name: str,
        doc_id: Optional[str] = None,
        department_id: Optional[str] = None,
        batch_size: int = 2,
    ) -> Dict[str, Any]:
        """
        Indexes an in-memory PDF from bytes (for FastAPI UploadFile handlers).
        """
        doc_identifier = doc_id or str(uuid.uuid4())
        logger.info(f"1. Rasterizing PDF bytes '{doc_name}' (ID: {doc_identifier}, Dept: {department_id})...")
        pages = self.pdf_processor.rasterize_pdf(pdf_source=pdf_bytes, doc_id=doc_identifier)
        total_pages = len(pages)
        logger.info(f"   Rasterized {total_pages} pages.")

        logger.info(f"2. Persisting {total_pages} page images...")
        for p in pages:
            image_url = self.storage.upload_page(
                doc_id=doc_identifier,
                page_num=p["page_num"],
                image_bytes=p["bytes"],
            )
            p["image_url"] = image_url

        logger.info(f"3. Encoding {total_pages} pages with ColQwen2...")
        pil_images = [p["image"] for p in pages]
        embeddings = self.encoder.encode_images(pil_images, batch_size=batch_size)

        logger.info(f"4. Indexing into Qdrant (MAX_SIM + Binary Quantization)...")
        records: List[Dict[str, Any]] = []
        for p, emb in zip(pages, embeddings):
            records.append(
                {
                    "doc_id": doc_identifier,
                    "doc_name": doc_name,
                    "department_id": department_id,
                    "page_num": p["page_num"],
                    "total_pages": total_pages,
                    "multivector": emb,
                    "image_url": p["image_url"],
                }
            )

        self.vector_store.upsert_pages(records)
        logger.info(f"Successfully indexed '{doc_name}' ({total_pages} pages) into Qdrant!")

        return {
            "doc_id": doc_identifier,
            "doc_name": doc_name,
            "department_id": department_id,
            "total_pages": total_pages,
            "pages": [
                {"page_num": p["page_num"], "image_url": p.get("image_url")}
                for p in pages
            ],
        }

    def index_pdf(
        self,
        pdf_path: str,
        doc_name: Optional[str] = None,
        doc_id: Optional[str] = None,
        department_id: Optional[str] = None,
        batch_size: int = 2,
    ) -> Dict[str, Any]:
        """
        Indexes an entire PDF from disk path.
        """
        path_obj = Path(pdf_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"PDF not found at {pdf_path}")

        name = doc_name or path_obj.name
        return self.index_pdf_bytes(
            pdf_bytes=path_obj.read_bytes(),
            doc_name=name,
            doc_id=doc_id,
            department_id=department_id,
            batch_size=batch_size,
        )

    def query(
        self,
        question: str,
        top_k: int = 2,
        doc_id: Optional[str] = None,
        department_id: Optional[str] = None,
        allowed_department_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Retrieves relevant pages using Late Interaction + Neighbor Expansion,
        then synthesizes visually grounded answer via Gemini.
        Enforces department multi-tenancy filters when provided.
        """
        logger.info(f"Executing Visual RAG Query: '{question}'")

        # 1. Retrieve & expand neighbor pages
        retrieved_pages = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            doc_id=doc_id,
            department_id=department_id,
            allowed_department_ids=allowed_department_ids,
        )

        if not retrieved_pages:
            return {
                "answer": "No relevant pages could be found for your query.",
                "cited_pages": [],
                "retrieved_pages": [],
                "model": "none",
            }

        # 2. Synthesize with Gemini
        synthesis = self.generator.generate_answer(
            query=question,
            retrieved_pages=retrieved_pages,
        )

        return {
            "answer": synthesis["answer"],
            "cited_pages": synthesis["cited_pages"],
            "retrieved_pages": [
                {
                    "doc_id": p["doc_id"],
                    "page_num": p["page_num"],
                    "score": p["score"],
                    "is_matched": p["is_matched"],
                    "image_url": p.get("image_url"),
                }
                for p in retrieved_pages
            ],
            "model": synthesis["model"],
        }


pipeline = FinancialVisualRAGPipeline()
