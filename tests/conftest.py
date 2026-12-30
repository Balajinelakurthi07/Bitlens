"""Keep pytest isolated even when a developer has a production .env."""
import os
import tempfile
import secrets

_root = tempfile.TemporaryDirectory()
for name in ("DATABASE_URL", "REDIS_URL", "REGISTRY_DATABASE_URL", "INGEST_QUEUE",
             "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGSMITH_API_KEY",
             "QDRANT_URL", "QDRANT_API_KEY", "S3_ENDPOINT_URL", "R2_ENDPOINT_URL",
             "GEMINI_API_KEY", "GEMINI_API", "SIGNUP_INVITE"):
    os.environ[name] = ""
os.environ.update(QDRANT_PATH=_root.name + "/index", LOCAL_STORAGE_DIR=_root.name + "/pages",
                  LANGSMITH_TRACING="false", SECRET_KEY=secrets.token_hex(32))
