"""Metadata-only traces. Never export prompts, PDFs, generated text or exception messages."""
import logging
import os
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

log = logging.getLogger("bitlens.trace")
current = ContextVar("trace", default=None)


@lru_cache
def client():
    if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        from langfuse import Langfuse
        return Langfuse()


@contextmanager
def span(name, **metadata):
    parent = current.get()
    start = time.perf_counter()
    obs = None
    try:
        lf = client()
        if lf and parent:
            obs = lf.start_observation(name=name, trace_context=parent, as_type="generation" if name.startswith("generation") else "span")
    except Exception:
        log.warning("Trace exporter unavailable")
    # Starlette resumes sync response iterators in separate execution contexts.
    child = None
    if obs and name != "generation.stream":
        child = current.set(dict(parent, parent_span_id=obs.id))
    failed = False
    try:
        yield metadata
    except BaseException:
        failed = True
        raise
    finally:
        if child:
            current.reset(child)
        ms = round((time.perf_counter() - start) * 1000, 2)
        log.info("trace=%s stage=%s ms=%s failed=%s details=%s",
                 (parent or {}).get("trace_id"), name, ms, failed, metadata)
        if obs:
            try:
                extra = {}
                if name.startswith("generation"):
                    extra = dict(model=metadata.get("model"), usage_details=metadata.get("usage"))
                obs.update(metadata=metadata, level="ERROR" if failed else "DEFAULT", **extra).end()
            except Exception:
                log.warning("Trace export skipped")


class TraceMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in (
                "/api/query", "/api/query/stream", "/api/upload"):
            return await self.app(scope, receive, send)
        identifier = uuid.uuid4().hex
        token = current.set({"trace_id": identifier})
        try:
            with span(scope["path"]) as info:
                async def respond(message):
                    if message["type"] == "http.response.start":
                        message["headers"].append((b"x-trace-id", identifier.encode()))
                        info["status"] = message["status"]
                    await send(message)
                await self.app(scope, receive, respond)
        finally:
            current.reset(token)
