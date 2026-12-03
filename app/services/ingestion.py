import hashlib
import io
import uuid
from typing import Tuple
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.document import Document, Chunk
from app.services.storage import storage_service


class IngestionService:
    """Orchestrates document hashing, storage, parsing, embedding, and indexing."""

    @staticmethod
    def compute_sha256(file_bytes: bytes) -> str:
        """Computes the SHA-256 hexadecimal hash of raw file bytes."""
        hasher = hashlib.sha256()
        hasher.update(file_bytes)
        return hasher.hexdigest()

    async def ingest_document(
        self,
        db: AsyncSession,
        file_bytes: bytes,
        filename: str,
        department_id: uuid.UUID,
        mime_type: str = "application/pdf",
    ) -> Tuple[Document, bool]:
        """
        Idempotently ingests a document.
        Returns: (Document, was_already_existing: bool)
        """
        content_hash = self.compute_sha256(file_bytes)

        # 1. Idempotency Check: check if already exists in this department
        query = select(Document).where(
            Document.department_id == department_id,
            Document.content_hash == content_hash,
        )
        result = await db.execute(query)
        existing_doc = result.scalar_one_or_none()

        if existing_doc:
            # Already ingested and unchanged! Return early.
            return existing_doc, True

        # 2. Upload raw file to S3
        file_obj = io.BytesIO(file_bytes)
        s3_key, s3_uri = storage_service.upload_file(
            file_obj=file_obj,
            filename=filename,
            department_id=department_id,
            content_type=mime_type,
        )

        # 3. Create Document DB entry
        new_doc = Document(
            department_id=department_id,
            filename=filename,
            file_uri=s3_uri,
            content_hash=content_hash,
            mime_type=mime_type,
            meta_info={"s3_key": s3_key, "file_size_bytes": len(file_bytes)},
        )
        db.add(new_doc)
        await db.flush()  # Flush to generate new_doc.id

        # 4. Ingest and Index Document
        if mime_type == "application/pdf" or filename.lower().endswith(".pdf"):
            # New Visually Grounded RAG Pipeline:
            # Rasterize with pypdfium2, encode with ColQwen2, store in Qdrant (MaxSim + BQ) and Cloudflare R2
            from src.pipeline import pipeline as visual_pipeline
            index_res = visual_pipeline.index_pdf_bytes(
                pdf_bytes=file_bytes,
                doc_name=filename,
                doc_id=str(new_doc.id),
                department_id=str(department_id),
            )
            # Create lightweight Chunk records for relational tracking
            chunk_objects = []
            for page in index_res.get("pages", []):
                chunk_obj = Chunk(
                    doc_id=new_doc.id,
                    department_id=department_id,
                    chunk_index=page["page_num"] - 1,
                    page_number=page["page_num"],
                    section_path=f"Page {page['page_num']}",
                    content=f"Visual page {page['page_num']} of {filename}",
                    modality="image",
                    asset_uri=page.get("image_url"),
                    enrichment={"page_num": page["page_num"], "total_pages": index_res.get("total_pages")},
                )
                chunk_objects.append(chunk_obj)
            if chunk_objects:
                db.add_all(chunk_objects)
        else:
            # Fallback for plain text files
            content_str = file_bytes.decode("utf-8", errors="ignore")
            chunk_obj = Chunk(
                doc_id=new_doc.id,
                department_id=department_id,
                chunk_index=0,
                page_number=1,
                section_path="Full Text",
                content=content_str[:4000],
                modality="text",
                enrichment={"type": "raw_text"},
            )
            db.add(chunk_obj)

        await db.commit()
        await db.refresh(new_doc)
        return new_doc, False


ingestion_service = IngestionService()

