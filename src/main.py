"""BitLens FastAPI Application: Auth, Strict RBAC Multi-Tenancy, Query Cache, Async Ingestion & Visual RAG."""

from contextlib import asynccontextmanager
from starlette.concurrency import run_in_threadpool
import base64
import hashlib
import hmac
import json
import logging
import re
import secrets
import threading
import time
import uuid
from collections import OrderedDict
from src.versions import day, timeline
from src import runtime, workflow, durable, verification
from src.telemetry import TraceMiddleware, span, current as trace_context
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Literal, Any, Dict, List, Optional

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.cache import query_cache
from src.config import settings, RELEASE
from src.pipeline import describe
from src.encoder import encoder
from src.generator import generator
from src.judge import judge
from src.pdf_processor import pdf_processor
from src.retriever import retriever
from src.storage import storage_service
from src.vector_store import vector_store

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("bitlens.api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static" / "dist"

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


@asynccontextmanager
async def lifespan(app):
    if not runtime.DURABLE:
        yield
        return
    stop, worker = await run_in_threadpool(durable.start, _run_ingestion_job)
    app.state.ingest_worker = worker
    try:
        yield
    finally:
        stop.set()
        durable.wake.set()
        await run_in_threadpool(worker.join, 5)


app = FastAPI(
    lifespan=lifespan,
    title="BitLens Visual Document Intelligence",
    description="OCR-Free Multimodal Late Interaction RAG with RBAC Multi-Tenancy and 1-Bit Binary Quantization.",
    version="2.1.0",
)

app.add_middleware(TraceMiddleware)

if (STATIC_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(STATIC_DIR / "assets")), name="assets")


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
        if payload.get("department_id") not in ROLE_PERMISSIONS or payload["sub"].startswith("demo-"):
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


user_store = UserStore()


# ---------------------------------------------------------------------------
# In-Memory Ingestion Job Registry
# ---------------------------------------------------------------------------
_jobs_lock = threading.RLock()
_jobs: Dict[str, Dict[str, Any]] = {}
_active_uploads: Dict[tuple[str, str], str] = {}


def _set_job(job_id: str, **updates: Any) -> None:
    if runtime.DURABLE:
        return durable.update(job_id, updates)
    if runtime.REDIS_URL:
        return runtime.update("job", job_id, dict(job_id=job_id, **updates))
    with _jobs_lock:
        if job_id not in _jobs:
            _jobs[job_id] = {"job_id": job_id}
        _jobs[job_id].update(updates)


def _get_job(job_id: str) -> Optional[Dict[str, Any]]:
    if runtime.DURABLE:
        return durable.lookup(job_id)
    if runtime.REDIS_URL:
        return runtime.lookup("job", job_id)
    with _jobs_lock:
        job = _jobs.get(job_id)
        return dict(job) if job is not None else None


# ---------------------------------------------------------------------------
# In-Memory Live Judge Audit Registry
# ---------------------------------------------------------------------------
_audits_lock = threading.RLock()
_audits: Dict[str, Dict[str, Any]] = {}


def _set_audit(audit_id: str, **updates: Any) -> None:
    if runtime.REDIS_URL:
        return runtime.update("audit", audit_id, dict(audit_id=audit_id, **updates))
    with _audits_lock:
        if audit_id not in _audits:
            _audits[audit_id] = {"audit_id": audit_id}
        _audits[audit_id].update(updates)


def _get_audit(audit_id: str) -> Optional[Dict[str, Any]]:
    if runtime.REDIS_URL:
        return runtime.lookup("audit", audit_id)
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
        with span("judge"):
            verdict = judge.evaluate(
                query=query_text, answer=answer_text, retrieved_pages=retrieved_pages,
            )
        with span("judge.result", score=verdict.get("overall_score")):
            _set_audit(audit_id, status="done", **verdict)
    except Exception as exc:
        logger.debug(f"Live judge audit {audit_id} skipped/failed: {exc}")
        _set_audit(audit_id, status="skipped", error="Processing failed")


# ---------------------------------------------------------------------------
# RBAC Role & Token Resolution
# ---------------------------------------------------------------------------
def _resolve_auth_context(request: Request) -> tuple[str, List[str], Dict[str, Any]]:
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

    raise HTTPException(status_code=401, detail="Please sign in to access this workspace.")


class SignUpRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=180)
    password: str = Field(..., min_length=6, max_length=128)
    invite: str = Field(default="", max_length=256)


class LoginRequest(BaseModel):
    email: Optional[str] = Field(default=None, max_length=180)
    password: Optional[str] = Field(default=None, max_length=128)


class QueryRequest(BaseModel):
    mode: Literal["fast", "verified"] = "fast"
    compare_to: Optional[date] = None
    as_of: Optional[date] = None
    query: Optional[str] = Field(default=None, description="User financial/legal question")
    question: Optional[str] = Field(default=None, description="Alias for query")
    doc_id: Optional[str] = Field(default=None, description="Optional document ID scope")
    department_id: Optional[str] = Field(default=None, description="Optional explicit department filter")
    top_k: int = Field(default=RELEASE.top_k, ge=1, le=16)

    audit: bool = Field(default=True, description="Run asynchronous VLM-as-a-Judge audit")


# ---------------------------------------------------------------------------
# Background PDF Ingestion Worker
# ---------------------------------------------------------------------------
def _run_ingestion_job(*args):
    job_id, _, _, dept, _, digest, family, *_ = args
    with span("ingestion") as info:
        try:
            with runtime.writer(dept, digest, family):
                _index_pdf(*args)
                info["stage"] = (_get_job(job_id) or {}).get("stage")
        except Exception:
            if runtime.DURABLE:
                raise
            _set_job(job_id, stage="failed", message="Indexing unavailable. Retry upload.")
            logger.exception("Writer failed")
            if runtime.QUEUED:
                raise
        finally:
            with _jobs_lock:
                _active_uploads.pop((dept, digest), None)


def _index_pdf(
    job_id: str,
    doc_id: str,
    doc_name: str,
    department_id: str,
    pdf_bytes: bytes,
    digest: str,
    series_id: str,
    valid_from: str,
    revision: bool,
) -> None:
    t0 = time.perf_counter()
    try:
        existing = vector_store.find_pdf(department_id, digest)
        if existing:
            if revision and (existing["series_id"] != series_id or existing["valid_from"] != valid_from):
                _set_job(job_id, stage="failed", message="This file already belongs to another revision. No changes made.")
                return
            runtime.publish(existing)
            _set_job(job_id, **existing, stage="ready", duplicate=True,
                     message="Already indexed. Opened the existing report.")
            return

        if revision:
            family = [d for d in runtime.documents(vector_store, [department_id])
                      if d["series_id"] == series_id]
            if not family or any(d["valid_from"] == valid_from for d in family):
                _set_job(job_id, stage="failed", message="Unknown report or effective date already in use.")
                return
        _set_job(
            job_id,
            stage="rendering",
            message="Rendering PDF pages",
        )
        with span("pdf.render"):
            pages = pdf_processor.rasterize_pdf(pdf_source=pdf_bytes, doc_id=doc_id)
        total_pages = len(pages)
        if total_pages == 0:
            raise ValueError("Uploaded PDF contains zero pages.")

        _set_job(job_id, total_pages=total_pages, completed_pages=0,
                 stage="storing", message="Saving page images")
        for p in pages:
            p["image_url"] = storage_service.upload_page(
                doc_id=doc_id,
                page_num=p["page_num"],
                image_bytes=p["bytes"],
            )
            _set_job(job_id, completed_pages=p["page_num"])

        _set_job(
            job_id,
            stage="encoding",
            total_pages=total_pages,
            completed_pages=0, message="Encoding visual patches",
        )
        pil_images = [p["image"] for p in pages]
        embeddings = []
        for offset in range(0, total_pages, 24):
            batch = pil_images[offset:offset + 24]
            with span("pdf.encode", pages=len(batch)):
                encoded = encoder.encode_images(batch, batch_size=8)
            if len(encoded) != len(batch):
                raise ValueError("Incomplete page embeddings")
            embeddings.extend(encoded)
            _set_job(job_id, completed_pages=len(embeddings))

        _set_job(
            job_id,
            stage="indexing",
            completed_pages=0, message="Indexing in Qdrant",
        )
        records = [
            {
                "doc_id": doc_id,
                "doc_name": doc_name,
                "department_id": department_id,
                "page_num": p["page_num"],
                "total_pages": total_pages,
                "multivector": emb,
                "pdf_sha256": digest,
                "series_id": series_id, "valid_from": valid_from,
                "image_url": p["image_url"],
            }
            for p, emb in zip(pages, embeddings)
        ]
        for offset in range(0, total_pages, 8):
            chunk = records[offset:offset + 8]
            with span("pdf.upsert", pages=len(chunk)):
                vector_store.upsert_pages(chunk)
            _set_job(job_id, completed_pages=offset + len(chunk))
        vector_store.publish_pdf(doc_id, department_id, digest)
        runtime.publish(dict(doc_id=doc_id, department_id=department_id, series_id=series_id,
                             valid_from=valid_from, doc_name=doc_name, total_pages=total_pages))

        # A changed catalog already produces a new snapshot cache key.
        if not runtime.DURABLE:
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
            error="Processing failed",
            elapsed_s=round(time.perf_counter() - t0, 2),
            message="Could not index this PDF.",
        )



# ---------------------------------------------------------------------------
# Routes: UI & Health
# ---------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def serve_index():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Build the frontend with npm --prefix web run build.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check():
    if runtime.DURABLE:
        if not app.state.ingest_worker.is_alive():
            raise HTTPException(503, "Ingestion worker stopped")
        return {"status": "ok", "ingestion": "postgres"}
    return {"status": "ok", "ingestion": "rq" if runtime.QUEUED else "background"}


@app.get("/api/cache/stats")
async def cache_stats(request: Request):
    _resolve_auth_context(request)
    return query_cache.stats()


# ---------------------------------------------------------------------------
# Routes: Authentication
# ---------------------------------------------------------------------------
# Bound unauthenticated login attempts on single-worker installations.
_auth_attempts: OrderedDict[str, tuple[float, int]] = OrderedDict()


def _limit_auth(request: Request):
    address = request.client.host if request.client else "unknown"
    if runtime.REDIS_URL:
        return runtime.limit("auth", address, 20)
    now = time.monotonic()
    start, count = _auth_attempts.pop(address, (now, 0))
    if now - start >= 60:
        start, count = now, 0
    _auth_attempts[address] = (start, count + 1)
    if len(_auth_attempts) > 4096:
        _auth_attempts.popitem(last=False)
    if count >= 20:
        raise HTTPException(429, "Too many attempts. Please wait a minute.")


@app.post("/api/auth/signup", status_code=201)
async def auth_signup(request: Request, body: SignUpRequest):
    _limit_auth(request)
    if not settings.SIGNUP_INVITE or not secrets.compare_digest(
        body.invite.encode(), settings.SIGNUP_INVITE.encode()
    ):
        raise HTTPException(status_code=403, detail="A valid workspace invitation is required.")
    dept = settings.SIGNUP_DEPARTMENT.strip().lower()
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
async def auth_login(request: Request, body: LoginRequest):
    _limit_auth(request)
    if not body.email or not body.password:
        raise HTTPException(status_code=400, detail="Email and password are required.")

    user = await user_store.get_by_email(body.email)
    if user is None or user["id"].startswith("demo-") or not _verify_password(body.password, user["password_hash"]):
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
    as_of: Optional[date] = None,
):
    resolved_role, allowed_depts, _ = _resolve_auth_context(request)

    when = day(as_of)
    history = timeline(runtime.documents(vector_store, allowed_depts), when)
    authorized_docs = [d for d in history if d["effective"]]
    return {
        "as_of": when, "history": history,
        "role": resolved_role,
        "department_id": resolved_role,
        "allowed_department_ids": allowed_depts,
        "documents": authorized_docs,
        "authorized_documents": authorized_docs,
        "restricted_documents": [],
    }


@app.post("/api/upload", status_code=202)
async def upload_pdf(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    series_id: Optional[str] = Form(None),
    valid_from: Optional[date] = Form(None),
    department_id: Optional[str] = Form(None),
):
    resolved_role, allowed_depts, profile = _resolve_auth_context(request)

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

    runtime.limit("upload", profile["id"], 10)
    pdf_bytes = await file.read(32 * 1024 * 1024 + 1)
    if len(pdf_bytes) > 32 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF size limit is 32 MiB.")
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    digest = hashlib.sha256(pdf_bytes).hexdigest()
    if series_id and not valid_from:
        raise HTTPException(422, "Choose an effective date for the revision.")
    start = day(valid_from)
    if runtime.DURABLE:
        doc = str(uuid.uuid5(uuid.NAMESPACE_URL, f"bitlens:{dept}:{digest}"))
        status = dict(job_id=str(uuid.uuid4()), doc_id=doc, doc_name=filename, department_id=dept,
                      series_id=series_id or doc, valid_from=start, stage="checking", total_pages=0,
                      completed_pages=0, elapsed_s=0.0, message="Queued for duplicate check")
        try:
            return await run_in_threadpool(durable.submit, status, pdf_bytes, digest,
                                           bool(series_id), trace_context.get())
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(503, str(exc)) from exc

    key = (dept, digest)
    with _jobs_lock:
        running = _active_uploads.get(key)
        if running:
            current = _get_job(running)
            if (series_id and current["series_id"] != series_id) or current["valid_from"] != start:
                raise HTTPException(409, "This file is being indexed with different version details.")
            return {**current, "joined": True}
        if series_id and any(_get_job(j)["series_id"] == series_id and _get_job(j)["department_id"] == dept
                             for j in _active_uploads.values()):
            raise HTTPException(409, "Wait for the current revision to finish.")

        job_id = str(uuid.uuid4())
        # Retrying a partial upload overwrites the same page IDs.
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"bitlens:{dept}:{digest}"))
        if not runtime.QUEUED:
            _active_uploads[key] = job_id
        _set_job(job_id, doc_id=doc_id, doc_name=filename, department_id=dept,
                 series_id=series_id or doc_id, valid_from=start, stage="checking", total_pages=0, completed_pages=0,
                 elapsed_s=0.0, message="Checking for duplicate reports")

    args = (job_id, doc_id, filename, dept, pdf_bytes, digest, series_id or doc_id, start, bool(series_id))
    if runtime.QUEUED:
        try:
            await run_in_threadpool(runtime.enqueue, args + (trace_context.get(),))
        except Exception as exc:
            raise HTTPException(503, "Upload queue unavailable. Retry later.") from exc
    else:
        background_tasks.add_task(_run_ingestion_job, *args)
    return _get_job(job_id)


@app.get("/api/jobs/{job_id}")
def get_job_status(request: Request, job_id: str):
    if runtime.DURABLE:
        try:
            job_id = str(uuid.UUID(job_id))
        except ValueError:
            raise HTTPException(404, "Unknown job.")
    _, allowed, _ = _resolve_auth_context(request)
    job = _get_job(job_id)
    if job is None or job.get("department_id") not in allowed:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if runtime.QUEUED and job.get("stage") not in ("failed", "ready"):
        if runtime.abandoned(job_id):
            return dict(job, stage="failed", message="Worker unavailable or job expired. Retry upload.")
    return job


@app.get("/api/audits/{audit_id}")
def get_audit_status(request: Request, audit_id: str):
    role, _, _ = _resolve_auth_context(request)
    audit = _get_audit(audit_id)
    if audit is None or audit.get("role") != role:
        raise HTTPException(status_code=404, detail=f"Audit '{audit_id}' not found.")
    return audit


@app.post("/api/query")
def query_documents(request: Request, body: QueryRequest, background_tasks: BackgroundTasks):
    t_total0 = time.perf_counter()

    query_text = (body.query or body.question or "").strip()
    if len(query_text) > 4000:
        raise HTTPException(400, "Question too long.")
    if not query_text:
        raise HTTPException(status_code=400, detail="Query text cannot be empty.")

    resolved_role, allowed_depts, profile = _resolve_auth_context(request)

    requested_dept = body.department_id.strip().lower() if body.department_id else None
    if requested_dept and requested_dept not in allowed_depts:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{resolved_role}' is not authorized to query department '{requested_dept}'.",
        )

    active_acl = (requested_dept or resolved_role).upper()

    runtime.limit("query", profile["id"], 60)
    catalogs, stamp = workflow.plan(vector_store, [requested_dept] if requested_dept else allowed_depts, body)
    meta = describe(RELEASE, settings, top_k=body.top_k, stream=body.mode == "verified",
                    compare=bool(body.compare_to), audit=body.audit or body.mode == "verified")
    if body.mode == "verified":
        meta = verification.describe(meta)
    cache_role = f"{resolved_role}:{stamp}:{meta['pipeline_id']}"
    with span("cache", bypassed=body.mode == "verified", **meta) as info:
        cached = None if body.mode == "verified" else query_cache.get(
            role=cache_role, department_id=requested_dept, doc_id=body.doc_id, query=query_text,
        )
        info["hit"] = cached is not None
    if cached is not None:
        cached["cache_hit"] = True
        cached["active_acl"] = active_acl
        cached["acl_scope"] = active_acl
        cached["total_ms"] = round((time.perf_counter() - t_total0) * 1000, 2)
        return cached

    t_search0 = time.perf_counter()
    retrieved_pages = workflow.search(retriever, query_text, body, requested_dept, allowed_depts, catalogs)
    search_ms = round((time.perf_counter() - t_search0) * 1000, 1)

    if body.mode == "verified":
        result = list(verification.run(query_text, body, retrieved_pages, meta))[-1]
        result.pop("type")
        return dict(**result, model=result["pipeline"]["model"], cache_hit=False,
                    retrieved_pages=[{**public_page(p), "image_url": f"/api/pages/{p['doc_id']}/{p['page_num']}"}
                                     for p in retrieved_pages],
                    audit_id=None, role=resolved_role, allowed_department_ids=allowed_depts,
                    active_acl=active_acl, acl_scope=active_acl, search_ms=search_ms,
                    total_ms=round((time.perf_counter()-t_total0)*1000, 2))

    if not retrieved_pages:
        return {
            "answer": "No authorized document pages matched your query.",
            "cited_pages": [],
            "retrieved_pages": [],
            "model": "none",
            "pipeline": dict(meta, model="none"),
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
    with span("generation", **meta) as info:
        if body.compare_to:
            metrics = {}
            answer = "".join(generator.stream_answer(workflow.prompt(query_text, body),
                                                       retrieved_pages, metrics=metrics))
            ids = sorted(set(map(int, re.findall(r"\[S(\d+)\]", answer))))
            synthesis = dict(answer=answer, cited_sources=ids,
                             cited_pages=[retrieved_pages[i-1]["page_num"] for i in ids
                                          if 1 <= i <= len(retrieved_pages)],
                             provider_version=metrics.get("provider_version"),
                             model=metrics.get("model", settings.GEMINI_MODEL), usage=metrics.get("usage"))
        else:
            synthesis = generator.generate_answer(query=query_text, retrieved_pages=retrieved_pages)
        info.update(provider_version=synthesis.get("provider_version"), model=synthesis["model"], usage=synthesis.get("usage"))
        if body.compare_to:
            info["invalid_citations"] = sum(not 1 <= i <= len(retrieved_pages) for i in ids)
        else:
            info["invalid_citations"] = len(set(synthesis["cited_pages"]) -
                                            {p["page_num"] for p in retrieved_pages})
    vlm_s = round(time.perf_counter() - t_vlm0, 2)

    serialized_pages = [
        {
            **{k: p.get(k) for k in ("series_id", "valid_from", "valid_to", "evidence_date")},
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
        _set_audit(audit_id, status="pending", role=resolved_role)
        background_tasks.add_task(
            _run_live_judge_audit,
            audit_id,
            query_text,
            re.sub(r"\[S(\d+)\]", r"[Page \1]", synthesis["answer"]) if body.compare_to else synthesis["answer"],
            [dict(p, page_num=i) for i, p in enumerate(retrieved_pages, 1)] if body.compare_to else retrieved_pages,
        )

    response_payload = {
        "answer": synthesis["answer"],
        "cited_sources": synthesis.get("cited_sources", []),
        "cited_pages": synthesis["cited_pages"],
        "retrieved_pages": serialized_pages,
        "model": synthesis["model"],
        "pipeline": dict(meta, model=synthesis["model"], provider_version=synthesis.get("provider_version")),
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
            role=cache_role,
            department_id=requested_dept,
            doc_id=body.doc_id,
            query=query_text,
            value=response_payload,
        )

    return response_payload


@app.get("/api/pages/{doc_id}/{page_num}")
def get_page_image(request: Request, doc_id: str, page_num: int):
    _, allowed, _ = _resolve_auth_context(request)
    docs = runtime.documents(vector_store, allowed)
    if not any(d["doc_id"] == doc_id and page_num <= d["total_pages"] for d in docs):
        raise HTTPException(status_code=404, detail="Page unavailable.")
    if page_num < 1:
        raise HTTPException(status_code=400, detail="page_num must be >= 1.")
    try:
        img_bytes = storage_service.get_page_bytes(doc_id=doc_id, page_num=page_num)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Page {page_num} for document '{doc_id}' not found.")
    return Response(
        content=img_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "private, no-store"},
    )


def public_page(page):
    return {key: page.get(key) for key in ("doc_id", "doc_name", "page_num", "total_pages",
            "score", "is_matched", "series_id", "valid_from", "valid_to", "evidence_date")}


@app.post("/api/query/stream")
def stream_documents(request: Request, body: QueryRequest, background_tasks: BackgroundTasks):
    """Newline-delimited JSON with early evidence and incremental Gemini output."""
    role, allowed, profile = _resolve_auth_context(request)
    query = (body.query or body.question or "").strip()
    if not 1 <= len(query) <= 4000:
        raise HTTPException(400, "Enter a question of up to 4000 characters.")
    dept = (body.department_id or "").strip().lower() or None
    if dept and dept not in allowed:
        raise HTTPException(403, "Department unavailable.")
    runtime.limit("query", profile["id"], 60)
    catalogs, stamp = workflow.plan(vector_store, [dept] if dept else allowed, body)
    meta = describe(RELEASE, settings, top_k=body.top_k, stream=True,
                    compare=bool(body.compare_to), audit=body.audit or body.mode == "verified")
    if body.mode == "verified":
        meta = verification.describe(meta)
    key = dict(role=f"stream:{role}:{stamp}:{meta['pipeline_id']}", department_id=dept,
               doc_id=body.doc_id, query=query)

    def event(kind, **data):
        return json.dumps({"type": kind, **data}) + "\n"

    def events():
        started = time.perf_counter()
        def elapsed():
            return round(1000 * (time.perf_counter() - started))

        try:
            yield event("status", message="Searching pages")
            with span("cache", bypassed=body.mode == "verified", **meta) as info:
                cached = None if body.mode == "verified" else query_cache.get(**key)
                info["hit"] = cached is not None
            if cached:
                yield event("sources", pages=cached["pages"], cached=True)
                yield event("delta", text=cached["text"], cached=True)
                yield event("done", pipeline=cached["pipeline"], cached=True, audit_id=cached["audit_id"], total_ms=elapsed())
                return
            pages = workflow.search(retriever, query, body, dept, allowed, catalogs)
            search_ms = elapsed()
            sources = [public_page(p) for p in pages]
            yield event("sources", pages=sources)
            if body.mode == "verified":
                for item in verification.run(query, body, pages, meta):
                    if item["type"] == "status":
                        yield event("status", message=item["message"])
                    else:
                        yield event("delta", text=item["answer"])
                        yield event("done", verification=item["verification"], pipeline=item["pipeline"],
                                    search_ms=search_ms, total_ms=elapsed(), audit_id=None)
                return
            text = ""
            audit_id = None
            pipeline = dict(meta, model="none")
            if not pages:
                yield event("delta", text="No matching pages found. Try another question or report.")
            else:
                with span("generation.stream", **meta) as info:
                    chunks = generator.stream_answer(workflow.prompt(query, body), pages, metrics=info)
                    for chunk in chunks:
                        info.setdefault("first_token_ms", elapsed())
                        text += chunk
                        yield event("delta", text=chunk)
                    info["invalid_citations"] = sum(not 1 <= int(i) <= len(pages)
                                                    for i in re.findall(r"\[S(\d+)\]", text))
                if body.audit:
                    audit_id = str(uuid.uuid4())
                    _set_audit(audit_id, status="pending", role=role)
                    # The existing evaluator expects page labels. Assign unique virtual
                    # page numbers to the retrieved images, in source order.
                    numbered = [dict(p, page_num=i) for i, p in enumerate(pages, 1)]
                    labeled = re.sub(r"\[S(\d+)\]", r"[Page \1]", text)
                    background_tasks.add_task(_run_live_judge_audit, audit_id, query, labeled, numbered)
                pipeline = dict(meta, model=info.get("model", settings.GEMINI_MODEL),
                                provider_version=info.get("provider_version"))
                query_cache.set(**key, value=dict(pipeline=pipeline, pages=sources, text=text, audit_id=audit_id))
            yield event("done", pipeline=pipeline, search_ms=search_ms, total_ms=elapsed(), audit_id=audit_id)
        except Exception:
            logger.exception("Document stream failed")
            yield event("error", message="Could not complete the answer. Please retry.")

    return StreamingResponse(events(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
