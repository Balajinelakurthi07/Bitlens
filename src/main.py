"""BitLens FastAPI Application: Auth, Strict RBAC Multi-Tenancy, Query Cache, Async Ingestion & Visual RAG."""

import base64
import hashlib
import hmac
import json
import logging
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.cache import query_cache
from src.config import settings
from src.encoder import encoder
from src.generator import generator
from src.judge import judge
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
ROLE_TITLES: Dict[str, str] = {
    "finance": "Senior Financial Analyst",
    "legal": "Legal Compliance Counsel",
    "executive": "Executive Officer",
}
VALID_DEPARTMENTS = ("finance", "legal", "executive")

app = FastAPI(
    title="BitLens Visual Document Intelligence",
    description="OCR-Free Multimodal Late Interaction RAG with RBAC Multi-Tenancy and 1-Bit Binary Quantization.",
    version="2.1.0",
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
# Password Hashing & Signed Session Tokens
# ---------------------------------------------------------------------------
def _hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_val = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_val.encode("utf-8"), 100_000)
    return f"{salt_val}${digest.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt_val, expected_hex = stored_hash.split("$", 1)
    candidate = _hash_password(password, salt=salt_val).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected_hex)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(val: str) -> bytes:
    pad = "=" * (-len(val) % 4)
    return base64.urlsafe_b64decode(val + pad)


def _create_token(user: Dict[str, Any], ttl_seconds: int = 86400 * 7) -> str:
    payload = {
        "sub": user["id"],
        "email": user["email"],
        "full_name": user["full_name"],
        "role_title": user["role_title"],
        "department_id": user["department_id"],
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(settings.SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def _decode_token(token: str) -> Optional[Dict[str, Any]]:
    try:
        payload_b64, sig_b64 = token.split(".", 1)
        expected_sig = hmac.new(
            settings.SECRET_KEY.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
        ).digest()
        if not hmac.compare_digest(expected_sig, _b64url_decode(sig_b64)):
            return None
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if int(payload.get("exp", 0)) < int(time.time()):
            return None
        if payload.get("department_id") not in ROLE_PERMISSIONS:
            return None
        return payload
    except Exception:
        return None


def _format_acl_filter(allowed_depts: List[str]) -> str:
    return f"must: department_id IN {json.dumps(allowed_depts)}"


def _public_user_profile(user: Dict[str, Any]) -> Dict[str, Any]:
    dept = user["department_id"]
    allowed = ROLE_PERMISSIONS[dept]
    return {
        "id": user["id"],
        "full_name": user["full_name"],
        "email": user["email"],
        "role_title": user["role_title"],
        "department_id": dept,
        "allowed_department_ids": allowed,
        "qdrant_acl_filter": _format_acl_filter(allowed),
        "created_at": user.get("created_at"),
    }


# ---------------------------------------------------------------------------
# User Store (Neon Postgres with Automatic In-Memory Fallback)
# ---------------------------------------------------------------------------
class UserStore:
    """Stores operator accounts in Neon Postgres when configured, falling back to in-memory storage."""

    def __init__(self):
        self._lock = threading.RLock()
        self._users_by_email: Dict[str, Dict[str, Any]] = {}
        self._pg_ready = False
        self._seed_demo_users()

    def _seed_demo_users(self) -> None:
        demos = [
            ("demo-finance", "Balaji Nelakurthi", "balaji.nelakurthi@enterprise.ai", "BitLensDemo2026!", "Senior Financial Analyst", "finance"),
            ("demo-legal", "Elena Vance", "elena.vance@enterprise.ai", "BitLensDemo2026!", "Legal Compliance Counsel", "legal"),
            ("demo-executive", "Marcus Thorne", "marcus.thorne@enterprise.ai", "BitLensDemo2026!", "Chief Financial Officer", "executive"),
        ]
        now_iso = datetime.now(timezone.utc).isoformat()
        for uid, name, email, pw, title, dept in demos:
            self._users_by_email[email] = {
                "id": uid,
                "full_name": name,
                "email": email,
                "password_hash": _hash_password(pw),
                "role_title": title,
                "department_id": dept,
                "created_at": now_iso,
            }

    async def _get_pg_conn(self):
        if not settings.DATABASE_URL:
            return None
        try:
            import asyncpg
            conn = await asyncpg.connect(dsn=settings.DATABASE_URL, timeout=4.0)
            if not self._pg_ready:
                await conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        id TEXT PRIMARY KEY,
                        full_name TEXT NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        password_hash TEXT NOT NULL,
                        role_title TEXT NOT NULL,
                        department_id TEXT NOT NULL,
                        created_at TIMESTAMPTZ DEFAULT NOW()
                    );
                    """
                )
                self._pg_ready = True
            return conn
        except Exception as exc:
            logger.debug(f"Neon Postgres unavailable, using in-memory user store: {exc}")
            return None

    async def get_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        norm_email = email.strip().lower()
        conn = await self._get_pg_conn()
        if conn is not None:
            try:
                row = await conn.fetchrow(
                    "SELECT id, full_name, email, password_hash, role_title, department_id, created_at FROM users WHERE email = $1",
                    norm_email,
                )
                if row:
                    return {
                        "id": row["id"],
                        "full_name": row["full_name"],
                        "email": row["email"],
                        "password_hash": row["password_hash"],
                        "role_title": row["role_title"],
                        "department_id": row["department_id"],
                        "created_at": row["created_at"].isoformat() if row["created_at"] else None,
                    }
            except Exception as exc:
                logger.warning(f"Postgres user lookup failed, checking memory: {exc}")
            finally:
                await conn.close()

        with self._lock:
            user = self._users_by_email.get(norm_email)
            return dict(user) if user else None

    async def create_user(
        self,
        full_name: str,
        email: str,
        password: str,
        department_id: str,
    ) -> Dict[str, Any]:
        norm_email = email.strip().lower()
        existing = await self.get_by_email(norm_email)
        if existing is not None:
            raise HTTPException(status_code=409, detail=f"An account with email '{norm_email}' already exists.")

        user = {
            "id": str(uuid.uuid4()),
            "full_name": full_name.strip(),
            "email": norm_email,
            "password_hash": _hash_password(password),
            "role_title": ROLE_TITLES[department_id],
            "department_id": department_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        conn = await self._get_pg_conn()
        if conn is not None:
            try:
                await conn.execute(
                    """
                    INSERT INTO users (id, full_name, email, password_hash, role_title, department_id)
                    VALUES ($1, $2, $3, $4, $5, $6)
                    """,
                    user["id"],
                    user["full_name"],
                    user["email"],
                    user["password_hash"],
                    user["role_title"],
                    user["department_id"],
                )
            except Exception as exc:
                logger.warning(f"Postgres user insert failed, storing in memory: {exc}")
            finally:
                await conn.close()

        with self._lock:
            self._users_by_email[norm_email] = user
        return dict(user)

    def get_demo_user(self, demo_role: str) -> Dict[str, Any]:
        email_map = {
            "finance": "balaji.nelakurthi@enterprise.ai",
            "legal": "elena.vance@enterprise.ai",
            "executive": "marcus.thorne@enterprise.ai",
        }
        with self._lock:
            return dict(self._users_by_email[email_map[demo_role]])


user_store = UserStore()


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
# In-Memory Live Judge Audit Registry
# ---------------------------------------------------------------------------
_audits_lock = threading.RLock()
_audits: Dict[str, Dict[str, Any]] = {}


def _set_audit(audit_id: str, **updates: Any) -> None:
    with _audits_lock:
        if audit_id not in _audits:
            _audits[audit_id] = {"audit_id": audit_id}
        _audits[audit_id].update(updates)


def _get_audit(audit_id: str) -> Optional[Dict[str, Any]]:
    with _audits_lock:
        audit = _audits.get(audit_id)
        return dict(audit) if audit is not None else None


def _run_live_judge_audit(
    audit_id: str,
    query_text: str,
    answer_text: str,
    retrieved_pages: List[Dict[str, Any]],
) -> None:
    try:
        verdict = judge.evaluate(
            query=query_text,
            answer=answer_text,
            retrieved_pages=retrieved_pages,
        )
        _set_audit(audit_id, status="done", **verdict)
    except Exception as exc:
        logger.debug(f"Live judge audit {audit_id} skipped/failed: {exc}")
        _set_audit(audit_id, status="skipped", error=str(exc))


# ---------------------------------------------------------------------------
# RBAC Role & Token Resolution
# ---------------------------------------------------------------------------
def _resolve_role_and_acls(role_raw: Optional[str]) -> tuple[str, List[str]]:
    role = (role_raw or "finance").strip().lower()
    if role not in ROLE_PERMISSIONS:
        raise HTTPException(
            status_code=403,
            detail=f"Invalid RBAC role '{role}'. Allowed roles: finance, legal, executive.",
        )
    return role, ROLE_PERMISSIONS[role]


def _resolve_auth_context(request: Request, explicit_role: Optional[str] = None) -> tuple[str, List[str], Dict[str, Any]]:
    """
    Resolves operator identity and strict RBAC department ACLs from:
    1) Authorization: Bearer <token>
    2) explicit_role / X-Role header / role query param
    """
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header.split(" ", 1)[1].strip()
        payload = _decode_token(token)
        if payload is None:
            raise HTTPException(status_code=401, detail="Invalid or expired authentication token.")
        dept = payload["department_id"]
        user_profile = {
            "id": payload["sub"],
            "full_name": payload["full_name"],
            "email": payload["email"],
            "role_title": payload["role_title"],
            "department_id": dept,
            "allowed_department_ids": ROLE_PERMISSIONS[dept],
            "qdrant_acl_filter": _format_acl_filter(ROLE_PERMISSIONS[dept]),
        }
        return dept, ROLE_PERMISSIONS[dept], user_profile

    role_raw = explicit_role or request.headers.get("X-Role") or request.query_params.get("role") or getattr(request.state, "role", "finance")
    resolved_role, allowed_depts = _resolve_role_and_acls(role_raw)
    demo_user = _public_user_profile(user_store.get_demo_user(resolved_role))
    return resolved_role, allowed_depts, demo_user


@app.middleware("http")
async def rbac_role_middleware(request: Request, call_next):
    """Extracts Bearer token or X-Role/role param and attaches RBAC ACLs to request.state."""
    auth_header = request.headers.get("Authorization", "")
    if auth_header.lower().startswith("bearer "):
        payload = _decode_token(auth_header.split(" ", 1)[1].strip())
        if payload:
            request.state.role = payload["department_id"]
            request.state.allowed_department_ids = ROLE_PERMISSIONS[payload["department_id"]]
            return await call_next(request)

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
class SignUpRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=180)
    password: str = Field(..., min_length=6, max_length=128)
    department_id: str = Field(default="finance")


class LoginRequest(BaseModel):
    email: Optional[str] = None
    password: Optional[str] = None
    demo_role: Optional[str] = None


class QueryRequest(BaseModel):
    query: Optional[str] = Field(default=None, description="User financial/legal question")
    question: Optional[str] = Field(default=None, description="Alias for query")
    doc_id: Optional[str] = Field(default=None, description="Optional document ID scope")
    department_id: Optional[str] = Field(default=None, description="Optional explicit department filter")
    top_k: int = Field(default=10, ge=1, le=16)
    role: Optional[str] = Field(default=None, description="Optional RBAC role override")
    audit: bool = Field(default=True, description="Run asynchronous VLM-as-a-Judge audit")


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

        _set_job(
            job_id,
            stage="encoding",
            total_pages=total_pages,
            message=f"Batch encoding {total_pages} visual pages via ColQwen2.5 on Modal GPU",
        )
        pil_images = [p["image"] for p in pages]
        embeddings = encoder.encode_images(pil_images, batch_size=8)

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
# Routes: UI & Health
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


# ---------------------------------------------------------------------------
# Routes: Authentication
# ---------------------------------------------------------------------------
@app.post("/api/auth/signup", status_code=201)
async def auth_signup(body: SignUpRequest):
    dept = (body.department_id or "finance").strip().lower()
    if dept not in VALID_DEPARTMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid department_id '{dept}'. Must be one of: finance, legal, executive.",
        )
    if "@" not in body.email:
        raise HTTPException(status_code=400, detail="Please enter a valid work email address.")

    user = await user_store.create_user(
        full_name=body.full_name,
        email=body.email,
        password=body.password,
        department_id=dept,
    )
    token = _create_token(user)
    return {"token": token, "user": _public_user_profile(user)}


@app.post("/api/auth/login")
async def auth_login(body: LoginRequest):
    if body.demo_role:
        demo_role = body.demo_role.strip().lower()
        if demo_role not in ROLE_PERMISSIONS:
            raise HTTPException(status_code=400, detail="Invalid demo_role. Choose finance, legal, or executive.")
        user = user_store.get_demo_user(demo_role)
        token = _create_token(user)
        return {"token": token, "user": _public_user_profile(user)}

    if not body.email or not body.password:
        raise HTTPException(status_code=400, detail="Email and password are required.")

    user = await user_store.get_by_email(body.email)
    if user is None or not _verify_password(body.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    token = _create_token(user)
    return {"token": token, "user": _public_user_profile(user)}


@app.get("/api/auth/me")
async def auth_me(request: Request):
    dept, allowed_depts, user_profile = _resolve_auth_context(request)
    return {
        "user": user_profile,
        "department_id": dept,
        "allowed_department_ids": allowed_depts,
        "qdrant_acl_filter": _format_acl_filter(allowed_depts),
    }


# ---------------------------------------------------------------------------
# Routes: Documents, Upload, Query & Page Serving
# ---------------------------------------------------------------------------
@app.get("/api/documents")
def list_documents(
    request: Request,
    role: Optional[str] = Query(default=None),
):
    resolved_role, allowed_depts, _ = _resolve_auth_context(request, explicit_role=role)

    restricted_depts = [d for d in VALID_DEPARTMENTS if d not in allowed_depts]
    restricted_docs: List[Dict[str, Any]] = []
    if restricted_depts:
        raw_restricted = vector_store.list_documents(allowed_department_ids=restricted_depts)
        restricted_docs = [
            {
                "doc_id": d["doc_id"],
                "doc_name": d["doc_name"],
                "department_id": d["department_id"],
                "total_pages": d.get("total_pages", 0),
                "locked": True,
                "required_department": (d.get("department_id") or "executive").upper(),
            }
            for d in raw_restricted
            if d.get("doc_id")
        ]

    authorized_docs = vector_store.list_documents(allowed_department_ids=allowed_depts)
    return {
        "role": resolved_role,
        "department_id": resolved_role,
        "allowed_department_ids": allowed_depts,
        "documents": authorized_docs,
        "authorized_documents": authorized_docs,
        "restricted_documents": restricted_docs,
    }


@app.post("/api/upload", status_code=202)
async def upload_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    department_id: Optional[str] = Form(None),
    role: Optional[str] = Form(None),
):
    resolved_role, allowed_depts, _ = _resolve_auth_context(request, explicit_role=role)

    dept = (department_id or resolved_role).strip().lower()
    if dept not in VALID_DEPARTMENTS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid department_id '{dept}'. Must be one of: finance, legal, executive.",
        )
    if dept not in allowed_depts:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{resolved_role}' cannot upload documents into department '{dept}'.",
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


@app.get("/api/audits/{audit_id}")
def get_audit_status(audit_id: str):
    audit = _get_audit(audit_id)
    if audit is None:
        raise HTTPException(status_code=404, detail=f"Audit '{audit_id}' not found.")
    return audit


@app.post("/api/query")
def query_documents(request: Request, body: QueryRequest, background_tasks: BackgroundTasks):
    t_total0 = time.perf_counter()

    query_text = (body.query or body.question or "").strip()
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")

    resolved_role, allowed_depts, _ = _resolve_auth_context(request, explicit_role=body.role)

    requested_dept = body.department_id.strip().lower() if body.department_id else None
    if requested_dept and requested_dept not in allowed_depts:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{resolved_role}' is not authorized to query department '{requested_dept}'.",
        )

    active_acl = (requested_dept or resolved_role).upper()

    cached = query_cache.get(
        role=resolved_role,
        department_id=requested_dept,
        doc_id=body.doc_id,
        query=query_text,
    )
    if cached is not None:
        cached["cache_hit"] = True
        cached["active_acl"] = active_acl
        cached["acl_scope"] = active_acl
        cached["total_ms"] = round((time.perf_counter() - t_total0) * 1000, 2)
        return cached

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
        return {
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
            "active_acl": active_acl,
            "acl_scope": active_acl,
        }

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
            "department_id": p.get("department_id") or resolved_role,
            "page_num": p["page_num"],
            "total_pages": p.get("total_pages") or 0,
            "score": round(float(p.get("score") or 0.0), 3),
            "is_matched": bool(p.get("is_matched", False)),
            "image_url": f"/api/pages/{p['doc_id']}/{p['page_num']}",
        }
        for p in retrieved_pages
    ]

    finish_reason = synthesis.get("finish_reason", "STOP")
    audit_id = None
    if body.audit and retrieved_pages:
        audit_id = str(uuid.uuid4())
        _set_audit(audit_id, status="pending")
        background_tasks.add_task(
            _run_live_judge_audit,
            audit_id,
            query_text,
            synthesis["answer"],
            retrieved_pages,
        )

    response_payload = {
        "answer": synthesis["answer"],
        "cited_pages": synthesis["cited_pages"],
        "retrieved_pages": serialized_pages,
        "model": synthesis["model"],
        "finish_reason": finish_reason,
        "audit_id": audit_id,
        "cache_hit": False,
        "search_ms": search_ms,
        "vlm_s": vlm_s,
        "total_ms": round((time.perf_counter() - t_total0) * 1000, 2),
        "role": resolved_role,
        "allowed_department_ids": allowed_depts,
        "active_acl": active_acl,
        "acl_scope": active_acl,
    }

    if finish_reason == "STOP":
        query_cache.set(
            role=resolved_role,
            department_id=requested_dept,
            doc_id=body.doc_id,
            query=query_text,
            value=response_payload,
        )

    return response_payload


@app.get("/api/pages/{doc_id}/{page_num}")
def get_page_image(doc_id: str, page_num: int):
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
