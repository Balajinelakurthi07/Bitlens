"""Neon-backed upload spool for a single free web service, with restart recovery."""
import logging
from contextlib import closing, contextmanager
from threading import Event, Thread, local

from psycopg2.extras import Json

from src import runtime
from src.telemetry import current

log = logging.getLogger(__name__)
wake = Event()
_local = local()


@contextmanager
def cursor():
    with closing(runtime.connect()) as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            yield cur


def initialize():
    with cursor() as cur:
        cur.execute("""CREATE TABLE IF NOT EXISTS bl_uploads (
            job_id uuid PRIMARY KEY, created_at timestamptz NOT NULL DEFAULT now(),
            status jsonb NOT NULL, payload bytea, digest text NOT NULL,
            revision boolean NOT NULL, trace jsonb, attempts int NOT NULL DEFAULT 0,
            finished_at timestamptz
        )""")
        cur.execute("""CREATE UNIQUE INDEX IF NOT EXISTS bl_active_digest
            ON bl_uploads ((status->>'department_id'), digest) WHERE finished_at IS NULL""")


def submit(status, pdf, digest, revision, trace):
    with cursor() as cur:
        # The transaction bounds both the backlog and concurrent duplicate submissions.
        cur.execute("BEGIN")
        cur.execute("SELECT pg_advisory_xact_lock(384772101)")
        cur.execute("""SELECT status FROM bl_uploads WHERE finished_at IS NULL
                       AND status->>'department_id'=%s AND digest=%s""",
                    (status["department_id"], digest))
        found = cur.fetchone()
        if found:
            if any(found[0][k] != status[k] for k in ("series_id", "valid_from")):
                raise ValueError("This upload has different version details.")
            result = {**found[0], "joined": True}
        else:
            cur.execute("SELECT coalesce(sum(octet_length(payload)),0) FROM bl_uploads WHERE finished_at IS NULL")
            if cur.fetchone()[0] + len(pdf) > 64 * 1024 * 1024:
                raise OverflowError("Upload queue is full. Please retry later.")
            cur.execute("""INSERT INTO bl_uploads(job_id,status,payload,digest,revision,trace)
                           VALUES (%s,%s,%s,%s,%s,%s)""",
                        (status["job_id"], Json(status), pdf, digest, revision, Json(trace)))
            result = status
        cur.execute("COMMIT")
    wake.set()
    return result


def lookup(job_id):
    with cursor() as cur:
        cur.execute("SELECT status FROM bl_uploads WHERE job_id=%s AND (finished_at IS NULL OR "
                    "finished_at > now()-interval '1 day')", (job_id,))
        row = cur.fetchone()
        return row[0] if row else None


def update(job_id, updates):
    terminal = updates.get("stage") in ("ready", "failed")
    cur = _local.cur
    cur.execute("""UPDATE bl_uploads SET status=status || %s::jsonb,
                   payload=CASE WHEN %s THEN NULL ELSE payload END,
                   finished_at=CASE WHEN %s THEN now() ELSE NULL END
                   WHERE job_id=%s AND finished_at IS NULL""",
                (Json(updates), terminal, terminal, job_id))


def drain(run, stop):
    with cursor() as cur:
        # Keep the session lock through processing. A dead process releases it automatically.
        cur.execute("SELECT pg_try_advisory_lock(384772102)")
        if not cur.fetchone()[0]:
            return False
        cur.execute("DELETE FROM bl_uploads WHERE finished_at < now()-interval '1 day'")
        while not stop.is_set():
            cur.execute("""UPDATE bl_uploads SET attempts=attempts+1
                           WHERE job_id=(SELECT job_id FROM bl_uploads WHERE finished_at IS NULL
                                         ORDER BY created_at LIMIT 1)
                           RETURNING status,payload,digest,revision,trace,attempts""")
            row = cur.fetchone()
            if not row:
                return True
            status, data, digest, revision, trace, attempts = row
            job = status["job_id"]
            _local.cur = cur
            token = current.set(trace)
            try:
                if attempts > 3:
                    update(job, dict(stage="failed", message="Repeated interruptions. Retry upload."))
                    continue
                run(job, status["doc_id"], status["doc_name"], status["department_id"],
                    bytes(data), digest, status["series_id"], status["valid_from"], revision)
            finally:
                current.reset(token)
                del _local.cur
    return True


def start(run):
    stop = Event()

    def consume():
        while not stop.is_set():
            wake.wait()
            wake.clear()
            if stop.is_set():
                break
            try:
                if drain(run, stop):
                    continue
            except Exception:
                log.exception("Upload worker interrupted, reconnecting")
            stop.wait(5)
            wake.set()

    initialize()
    worker = Thread(target=consume, name="bitlens-ingestion", daemon=True)
    worker.start()
    wake.set()
    return stop, worker
