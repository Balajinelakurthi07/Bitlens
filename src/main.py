"""BitLens FastAPI Application: RBAC Multi-Tenancy, Query Cache, Async PDF Ingestion & Visual RAG."""

import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.cache import query_cache
from src.encoder import encoder
from src.generator import generator
from src.pdf_processor import pdf_processor
from src.retriever import retriever
from src.storage import storage_service
from src.vector_store import vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("bitlens.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

ROLE_PERMISSIONS: Dict[str, List[str]] = {
    "finance": ["finance"],
    "legal": ["legal"],
    "executive": ["finance", "legal", "executive"],
}
VALID_DEPARTMENTS = {"finance", "legal", "executive"}

app = FastAPI(
    title="BitLens Visual Document Intelligence",
    description="OCR-Free Multimodal Late Interaction RAG with RBAC Multi-Tenancy and 1-Bit Binary Quantization.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# In-Memory Ingestion Job Registry
# ---------------------------------------------------------------------------
_jobs_lock = threading.RLock()
_jobs: Dict[str, Dict[str, Any]] = {}


def _set_job(job_id: str, **updates: Any) -> None:
    with _jobs_lock:
        if job_id not in _jobs:
            _jobs[job_id] = {"job_id": job_id}
        _jobs[job_id].update(updates)


def _get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None


# ---------------------------------------------------------------------------
# RBAC Role Middleware & Helpers
# ---------------------------------------------------------------------------
def _resolve_role_and_acls(role_raw: Optional[str]) -> tuple[str, List[str]]:
    role = (role_raw or "finance").strip().lower()
    if role not in ROLE_PERMISSIONS:
        raise HTTPException(
            status_code=403,
            detail=f"Invalid RBAC role '{role}'. Allowed roles: finance, legal, executive.",
        )
    return role, ROLE_PERMISSIONS[role]


@app.middleware("http")
async def rbac_role_middleware(request: Request, call_next):
    """Extracts X-Role header or role query param and attaches RBAC ACLs to request.state."""
    role_raw = request.headers.get("X-Role") or request.query_params.get("role")
    if role_raw:
        role_norm = role_raw.strip().lower()
        if role_norm not in ROLE_PERMISSIONS and request.url.path.startswith("/api/"):
            return JSONResponse(
                status_code=403,
                content={"detail": f"Invalid RBAC role '{role_norm}'. Allowed roles: finance, legal, executive."},
            )
        request.state.role = role_norm if role_norm in ROLE_PERMISSIONS else "finance"
    else:
        request.state.role = "finance"
    request.state.allowed_department_ids = ROLE_PERMISSIONS[request.state.role]
    return await call_next(request)


# ---------------------------------------------------------------------------
# Request / Response Schemas
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    query: Optional[str] = Field(default=None, description="User financial/legal question")
    question: Optional[str] = Field(default=None, description="Alias for query")
    doc_id: Optional[str] = Field(default=None, description="Optional document ID scope")
    department_id: Optional[str] = Field(default=None, description="Optional explicit department filter")
    top_k: int = Field(default=2, ge=1, le=8)
    role: Optional[str] = Field(default=None, description="Optional RBAC role override")


# ---------------------------------------------------------------------------
# Background PDF Ingestion Worker
# ---------------------------------------------------------------------------
def _run_ingestion_job(
    job_id: str,
    doc_id: str,
    doc_name: str,
    department_id: str,
    pdf_bytes: bytes,
) -> None:
    t0 = time.perf_counter()
    try:
        # Stage 1: Rendering
        _set_job(
            job_id,
            stage="rendering",
            message="Rendering 150 DPI page images & uploading to Cloudflare R2",
        )
        pages = pdf_processor.rasterize_pdf(pdf_source=pdf_bytes, doc_id=doc_id)
        total_pages = len(pages)
        if total_pages == 0:
            raise ValueError("Uploaded PDF contains zero pages.")

        for p in pages:
            p["image_url"] = storage_service.upload_page(
                doc_id=doc_id,
                page_num=p["page_num"],
                image_bytes=p["bytes"],
            )

        # Stage 2: Encoding
        _set_job(
            job_id,
            stage="encoding",
            total_pages=total_pages,
            message=f"Batch encoding {total_pages} visual pages via ColQwen2.5 on Modal GPU",
        )
        pil_images = [p["image"] for p in pages]
        embeddings = encoder.encode_images(pil_images, batch_size=8)

        # Stage 3: Indexing
        _set_job(
            job_id,
            stage="indexing",
            message="Quantizing 1-bit RAM vectors & upserting to Qdrant",
        )
        records = [
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "department_id": department_id,
                "page_num": p["page_num"],
                "total_pages": total_pages,
                "multivector": emb,
                "image_url": p["image_url"],
            }
            for p, emb in zip(pages, embeddings)
        ]
        vector_store.upsert_pages(records)

        # Invalidate cached queries when corpus changes
        query_cache.clear()

        elapsed_s = round(time.perf_counter() - t0, 2)
        _set_job(
            job_id,
            stage="ready",
            doc_id=doc_id,
            doc_name=doc_name,
            department_id=department_id,
            total_pages=total_pages,
            elapsed_s=elapsed_s,
            message=f"Indexed '{doc_name}' ({total_pages} pages) in {elapsed_s}s",
        )
        logger.info(f"Job {job_id} complete: '{doc_name}' ({total_pages} pages) in {elapsed_s}s")
    except Exception as exc:
        logger.exception(f"Job {job_id} failed: {exc}")
        _set_job(
            job_id,
            stage="failed",
            error=str(exc),
            elapsed_s=round(time.perf_counter() - t0, 2),
            message=f"Ingestion failed: {exc}",
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "qdrant_remote": vector_store.is_remote,
        "collection": vector_store.collection_name,
        "cache": query_cache.stats(),
    }


@app.get("/api/cache/stats")
async def cache_stats():
    return query_cache.stats()


@app.get("/api/documents")
async def list_documents(
    request: Request,
    role: Optional[str] = Query(default=None),
):
    resolved_role, allowed_depts = _resolve_role_and_acls(
        role or request.headers.get("X-Role") or getattr(request.state, "role", "finance")
    )
    docs = vector_store.list_documents(allowed_department_ids=allowed_depts)
    return {
        "role": resolved_role,
        "allowed_department_ids": allowed_depts,
        "documents": docs,
    }


@app.post("/api/upload", status_code=202)
async def upload_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    department_id: str = Form("finance"),
    role: Optional[str] = Form(None),
):
    _resolve_role_and_acls(role or request.headers.get("X-Role") or getattr(request.state, "role", "finance"))

    dept = (department_id or "finance").strip().lower()
    if dept not in VALID_DEPARTMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid department_id '{dept}'. Must be one of: finance, legal, executive.",
        )

    filename = Path(file.filename or "document.pdf").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    job_id = str(uuid.uuid4())
    doc_id = str(uuid.uuid4())

    _set_job(
        job_id,
        doc_id=doc_id,
        doc_name=filename,
        department_id=dept,
        stage="rendering",
        total_pages=0,
        elapsed_s=0.0,
        message="Rendering 150 DPI page images & uploading to Cloudflare R2",
    )

    background_tasks.add_task(_run_ingestion_job, job_id, doc_id, filename, dept, pdf_bytes)

    return JSONResponse(
        status_code=202,
        content={
            "job_id": job_id,
            "doc_id": doc_id,
            "doc_name": filename,
            "department_id": dept,
            "stage": "rendering",
        },
    )


@app.get("/api/jobs/{job_id}")
async def get_job_status(job_id: str):
    job = _get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@app.post("/api/query")
async def query_documents(request: Request, body: QueryRequest):
    t_total0 = time.perf_counter()

    query_text = (body.query or body.question or "").strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")

    resolved_role, allowed_depts = _resolve_role_and_acls(
        body.role or request.headers.get("X-Role") or request.query_params.get("role") or getattr(request.state, "role", "finance")
    )

    requested_dept = body.department_id.strip().lower() if body.department_id else None
    if requested_dept and requested_dept not in allowed_depts:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{resolved_role}' is not authorized to query department '{requested_dept}'.",
        )

    # 1. Check thread-safe QueryCache before Modal/Qdrant/Gemini
    cached = query_cache.get(
        role=resolved_role,
        department_id=requested_dept,
        doc_id=body.doc_id,
        query=query_text,
    )
    if cached is not None:
        cached["cache_hit"] = True
        cached["total_ms"] = round((time.perf_counter() - t_total0) * 1000, 2)
        return cached

    # 2. Visual Retrieval (Modal/Local ColQwen + Qdrant MAX_SIM + Neighbor Expansion)
    t_search0 = time.perf_counter()
    retrieved_pages = retriever.retrieve(
        query=query_text,
        top_k=body.top_k,
        doc_id=body.doc_id,
        department_id=requested_dept,
        allowed_department_ids=allowed_depts,
    )
    search_ms = round((time.perf_counter() - t_search0) * 1000, 1)

    if not retrieved_pages:
        empty_payload = {
            "answer": "No authorized document pages matched your query.",
            "cited_pages": [],
            "retrieved_pages": [],
            "model": "none",
            "cache_hit": False,
            "search_ms": search_ms,
            "vlm_s": 0.0,
            "total_ms": round((time.perf_counter() - t_total0) * 1000, 2),
            "role": resolved_role,
            "allowed_department_ids": allowed_depts,
            "acl_scope": (requested_dept or ",".join(allowed_depts)).upper(),
        }
        return empty_payload

    # 3. Grounded VLM Synthesis via Gemini
    t_vlm0 = time.perf_counter()
    synthesis = generator.generate_answer(
        query=query_text,
        retrieved_pages=retrieved_pages,
    )
    vlm_s = round(time.perf_counter() - t_vlm0, 2)

    serialized_pages = [
        {
            "doc_id": p["doc_id"],
            "doc_name": p.get("doc_name") or "Document",
            "department_id": p.get("department_id") or "finance",
            "page_num": p["page_num"],
            "total_pages": p.get("total_pages") or 0,
            "score": round(float(p.get("score") or 0.0), 3),
            "is_matched": bool(p.get("is_matched", False)),
            "image_url": f"/api/pages/{p['doc_id']}/{p['page_num']}",
        }
        for p in retrieved_pages
    ]

    response_payload = {
        "answer": synthesis["answer"],
        "cited_pages": synthesis["cited_pages"],
        "retrieved_pages": serialized_pages,
        "model": synthesis["model"],
        "cache_hit": False,
        "search_ms": search_ms,
        "vlm_s": vlm_s,
        "total_ms": round((time.perf_counter() - t_total0) * 1000, 2),
        "role": resolved_role,
        "allowed_department_ids": allowed_depts,
        "acl_scope": (requested_dept or ",".join(allowed_depts)).upper(),
    }

    query_cache.set(
        role=resolved_role,
        department_id=requested_dept,
        doc_id=body.doc_id,
        query=query_text,
        value=response_payload,
    )

    return response_payload


@app.get("/api/pages/{doc_id}/{page_num}")
async def get_page_image(doc_id: str, page_num: int):
    if page_num < 1:
        raise HTTPException(status_code=400, detail="page_num must be >= 1.")
    try:
        img_bytes = storage_service.get_page_bytes(doc_id=doc_id, page_num=page_num)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Page {page_num} for document '{doc_id}' not found.")
    return Response(
        content=img_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=86400"},
    )
