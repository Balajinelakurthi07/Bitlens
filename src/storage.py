import io
import os
import logging
from pathlib import Path
from typing import Optional, Tuple
import boto3
from botocore.config import Config
from src.config import settings

logger = logging.getLogger(__name__)


class StorageService:
    """Manages page image persistence via Cloudflare R2 (S3-compatible) with local filesystem fallback."""

    def __init__(self):
        self.bucket = settings.s3_bucket
        self.local_dir = Path(settings.LOCAL_STORAGE_DIR)
        self.local_dir.mkdir(parents=True, exist_ok=True)
        self.s3_client = None

        if settings.s3_endpoint and settings.s3_access_key and settings.s3_secret_key:
            try:
                self.s3_client = boto3.client(
                    "s3",
                    endpoint_url=settings.s3_endpoint,
                    aws_access_key_id=settings.s3_access_key,
                    aws_secret_access_key=settings.s3_secret_key,
                    region_name="auto",
                    config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
                )
                logger.info(f"Initialized Cloudflare R2 storage for bucket '{self.bucket}'")
            except Exception as e:
                logger.warning(f"Failed to initialize S3 client, will use local storage fallback: {e}")

    def upload_page(self, doc_id: str, page_num: int, image_bytes: bytes) -> str:
        """
        Uploads page JPEG bytes. Returns public/s3 URI.
        Falls back to local file path if S3 is unavailable.
        """
        key = f"financial-reports/{doc_id}/page_{page_num}.jpg"

        # 1. Try Cloudflare R2
        if self.s3_client:
            try:
                self.s3_client.put_object(
                    Bucket=self.bucket,
                    Key=key,
                    Body=image_bytes,
                    ContentType="image/jpeg",
                )
                return f"s3://{self.bucket}/{key}"
            except Exception as e:
                logger.warning(f"R2 upload failed for {key}, saving locally: {e}")

        # 2. Local fallback
        doc_dir = self.local_dir / doc_id
        doc_dir.mkdir(parents=True, exist_ok=True)
        file_path = doc_dir / f"page_{page_num}.jpg"
        file_path.write_bytes(image_bytes)
        return str(file_path.resolve())

    def get_page_bytes(self, doc_id: str, page_num: int, image_url: Optional[str] = None) -> bytes:
        """
        Retrieves page JPEG bytes by doc_id and page_num, or direct URI.
        """
        key = f"financial-reports/{doc_id}/page_{page_num}.jpg"

        # 1. Try Cloudflare R2 if configured
        if self.s3_client:
            try:
                response = self.s3_client.get_object(Bucket=self.bucket, Key=key)
                return response["Body"].read()
            except Exception as e:
                logger.debug(f"Could not fetch {key} from R2: {e}")

        # 2. Try local disk
        local_path = self.local_dir / doc_id / f"page_{page_num}.jpg"
        if local_path.exists():
            return local_path.read_bytes()

        # 3. If image_url was given as local path
        if image_url and Path(image_url).exists():
            return Path(image_url).read_bytes()

        raise FileNotFoundError(f"Page image for doc {doc_id} page {page_num} not found in R2 or local storage.")


storage_service = StorageService()
