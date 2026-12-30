import secrets
import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
try:
    from dotenv import load_dotenv
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH)
except ImportError:
    pass


from src.pipeline import load_release

RELEASE = load_release(os.getenv("BITLENS_RELEASE", "v1"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_PATH) if ENV_PATH.exists() else None,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database (Neon Postgres, optional - falls back to in-memory store)
    DATABASE_URL: Optional[str] = None
    SECRET_KEY: str = secrets.token_urlsafe(48)
    SIGNUP_INVITE: Optional[str] = None
    SIGNUP_DEPARTMENT: str = "finance"

    # Qdrant Vector Store
    QDRANT_URL: Optional[str] = None
    QDRANT_API_KEY: Optional[str] = None
    QDRANT_COLLECTION: str = "financial_reports_colqwen"
    QDRANT_PATH: str = "./data/qdrant"

    # Gemini Multimodal LLM
    GEMINI_API_KEY: Optional[str] = None
    GEMINI_API: Optional[str] = None
    GEMINI_MODEL: str = RELEASE.generator
    VLM_MODEL_NAME: str = RELEASE.generator

    # ColQwen Visual Embedding Model (vidore/colqwen2-v1.0 or vidore/colqwen2.5-v0.2)
    COLQWEN_MODEL_NAME: str = RELEASE.encoder

    # Cloudflare R2 / S3 Storage
    R2_ENDPOINT_URL: Optional[str] = None
    R2_ACCESS_KEY_ID: Optional[str] = None
    R2_SECRET_ACCESS_KEY: Optional[str] = None
    R2_BUCKET_NAME: str = "productionrag"

    # Fallback to general S3 / AWS envs from .env
    S3_ENDPOINT_URL: Optional[str] = None
    AWS_ACCESS_KEY_ID: Optional[str] = None
    AWS_SECRET_ACCESS_KEY: Optional[str] = None
    S3_BUCKET_NAME: Optional[str] = None

    # Local disk fallback
    LOCAL_STORAGE_DIR: str = "./storage/pages"

    # PDF Processing Parameters
    IMAGE_SCALE: float = 2.0  # ~144-150 DPI
    MAX_IMAGE_EDGE: int = 1280
    JPEG_QUALITY: int = 85

    @property
    def gemini_key(self) -> Optional[str]:
        return self.GEMINI_API_KEY or self.GEMINI_API or os.getenv("GEMINI_API_KEY") or os.getenv("GEMINI_API")

    @property
    def s3_endpoint(self) -> Optional[str]:
        return self.R2_ENDPOINT_URL or self.S3_ENDPOINT_URL or os.getenv("S3_ENDPOINT_URL")

    @property
    def s3_access_key(self) -> Optional[str]:
        return self.R2_ACCESS_KEY_ID or self.AWS_ACCESS_KEY_ID or os.getenv("AWS_ACCESS_KEY_ID")

    @property
    def s3_secret_key(self) -> Optional[str]:
        return self.R2_SECRET_ACCESS_KEY or self.AWS_SECRET_ACCESS_KEY or os.getenv("AWS_SECRET_ACCESS_KEY")

    @property
    def s3_bucket(self) -> str:
        return self.R2_BUCKET_NAME or self.S3_BUCKET_NAME or "productionrag"


settings = Settings()

if os.getenv("RENDER") == "true" and not os.getenv("SECRET_KEY"):
    raise ValueError("Set a persistent SECRET_KEY in Render before starting BitLens.")
if len(settings.SECRET_KEY) < 32 or settings.SECRET_KEY == "bitlens-orbital-telemetry-secret-key":
    raise ValueError("Use a new random SECRET_KEY of at least 32 characters.")
