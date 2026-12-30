"""Optional shared infrastructure. Never fall back to a different ACL/catalog on errors."""
import hashlib
import json
import os
import threading
from contextlib import contextmanager
from functools import lru_cache

from fastapi import HTTPException
from src.config import settings

REDIS_URL = os.getenv("REDIS_URL")
REGISTRY = os.getenv("REGISTRY_DATABASE_URL")
QUEUED = os.getenv("INGEST_QUEUE") == "rq"
DURABLE = bool(REGISTRY and not QUEUED and os.getenv("INGEST_QUEUE") in (None, "", "postgres"))
if QUEUED and not (REDIS_URL and REGISTRY and settings.QDRANT_URL):
    raise RuntimeError("RQ requires Redis, a registry and shared Qdrant. Share page storage too.")


@lru_cache
def redis_client():
    from redis import Redis
    return Redis.from_url(REDIS_URL, socket_connect_timeout=3, socket_timeout=5)


def limit(kind, identity, maximum):
    if REDIS_URL:
        key = "bl:limit:" + kind + ":" + hashlib.sha256(identity.encode()).hexdigest()
        pipe = redis_client().pipeline()
        n, _ = pipe.incr(key).expire(key, 60, nx=True).execute()
        if n > maximum:
            raise HTTPException(429, "Rate limit exceeded. Retry in one minute.")


def update(kind, identifier, values):
    key = "bl:" + kind + ":" + identifier
    encoded = {k: json.dumps(v) for k, v in values.items()}
    redis_client().pipeline().hset(key, mapping=encoded).expire(key, 86400).execute()


def lookup(kind, identifier):
    raw = redis_client().hgetall("bl:" + kind + ":" + identifier)
    return {k.decode(): json.loads(v) for k, v in raw.items()} or None


def enqueue(args):
    from rq import Queue
    from rq.serializers import JSONSerializer
    import base64
    data = list(args)
    data[4] = base64.b64encode(data[4]).decode()
    Queue("bitlens", connection=redis_client(), serializer=JSONSerializer).enqueue_call(
        "src.runtime.process", args=data, job_id=args[0], timeout=1800,
        description="Index BitLens PDF", result_ttl=0, failure_ttl=3600, ttl=3600)


def process(*args):
    from src.main import _run_ingestion_job
    import base64
    data = list(args)
    data[4] = base64.b64decode(data[4])
    from src.telemetry import current
    token = current.set(data.pop())
    try:
        _run_ingestion_job(*data)
    finally:
        current.reset(token)


def connect():
    import psycopg2
    return psycopg2.connect(REGISTRY, connect_timeout=5)


def migrate():
    """Run once with writers stopped before enabling registry reads."""
    from src.vector_store import vector_store
    from contextlib import closing
    with closing(connect()) as conn, conn, conn.cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS bl_documents (
            doc_id text PRIMARY KEY, department_id text NOT NULL, series_id text NOT NULL,
            valid_from date, doc_name text NOT NULL, total_pages integer NOT NULL,
            published_at timestamptz NOT NULL DEFAULT now(),
            UNIQUE(department_id, series_id, valid_from));
            CREATE UNIQUE INDEX IF NOT EXISTS bl_legacy ON bl_documents
            (department_id,series_id) WHERE valid_from IS NULL""")
        for doc in vector_store.list_documents():
            insert(cur, doc)


def insert(cur, doc):
    cur.execute("""INSERT INTO bl_documents
        (doc_id,department_id,series_id,valid_from,doc_name,total_pages)
        VALUES (%(doc_id)s,%(department_id)s,%(series_id)s,%(valid_from)s,%(doc_name)s,%(total_pages)s)
        ON CONFLICT (doc_id) DO NOTHING""", doc)


def documents(store, allowed):
    if not REGISTRY:
        return store.list_documents(allowed_department_ids=allowed)
    from contextlib import closing
    from psycopg2.extras import RealDictCursor
    with closing(connect()) as conn, conn.cursor(cursor_factory=RealDictCursor) as cur:
        cur.execute("""SELECT doc_id,department_id,series_id,to_char(valid_from,'YYYY-MM-DD') AS valid_from,
                       doc_name,total_pages FROM bl_documents WHERE department_id=ANY(%s)
                       ORDER BY doc_name""", (allowed,))
        return [dict(row) for row in cur]


_writer = threading.local()


@contextmanager
def writer(dept, digest, family):
    if not REGISTRY:
        yield
        return
    conn = connect()
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            for key in ("hash:" + digest, "series:" + family):
                cur.execute("SELECT pg_advisory_lock(hashtextextended(%s,0))", (dept + ":" + key,))
            _writer.cursor = cur
            yield
    finally:
        _writer.cursor = None
        conn.close()


def publish(doc):
    if REGISTRY:
        insert(_writer.cursor, doc)


if __name__ == "__main__":
    migrate()


def embedding(query, encoder, info):
    if not REDIS_URL:
        return encoder.encode_query(query)
    from src.encoder import MODEL_NAME
    key = "bl:embedding:" + hashlib.sha256((MODEL_NAME + ":" + query).encode()).hexdigest()
    raw = redis_client().get(key)
    info["hit"] = raw is not None
    if raw:
        return json.loads(raw)
    result = encoder.encode_query(query)
    redis_client().setex(key, 3600, json.dumps(result))
    return result


def abandoned(job_id):
    from rq.job import Job
    from rq.exceptions import NoSuchJobError
    from rq.serializers import JSONSerializer
    try:
        job = Job.fetch(job_id, connection=redis_client(), serializer=JSONSerializer)
        return job.get_status() in ("failed", "stopped", "canceled")
    except NoSuchJobError:
        # A finished job may have been removed between the two reads.
        return (lookup("job", job_id) or {}).get("stage") != "ready"
