import uuid
from typing import BinaryIO, Tuple
import boto3
from botocore.client import Config

from app.config import settings


class StorageService:
    def __init__(self):
        self.s3_client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT_URL,
            aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
            aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
            region_name=settings.AWS_REGION,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
            ),
        )
        self.bucket_name = settings.S3_BUCKET_NAME

    def upload_file(
        self,
        file_obj: BinaryIO,
        filename: str,
        department_id: uuid.UUID,
        content_type: str = "application/octet-stream",
    ) -> Tuple[str, str]:
        unique_id = uuid.uuid4().hex[:8]
        s3_key = f"departments/{department_id}/{unique_id}_{filename}"

        self.s3_client.upload_fileobj(
            file_obj,
            self.bucket_name,
            s3_key,
            ExtraArgs={"ContentType": content_type},
        )

        s3_uri = f"s3://{self.bucket_name}/{s3_key}"
        return s3_key, s3_uri

    def upload_bytes(
        self,
        data: bytes,
        key: str,
        content_type: str = "application/octet-stream",
    ) -> Tuple[str, str]:
        self.s3_client.put_object(
            Bucket=self.bucket_name,
            Key=key,
            Body=data,
            ContentType=content_type,
        )
        s3_uri = f"s3://{self.bucket_name}/{key}"
        return key, s3_uri

    def get_bytes(self, s3_uri_or_key: str) -> bytes:
        """Downloads raw bytes from S3/R2 given an s3:// URI or key."""
        key = s3_uri_or_key
        prefix = f"s3://{self.bucket_name}/"
        if key.startswith(prefix):
            key = key[len(prefix):]
        elif key.startswith("s3://"):
            parts = key[5:].split("/", 1)
            if len(parts) == 2:
                key = parts[1]
        response = self.s3_client.get_object(Bucket=self.bucket_name, Key=key)
        return response["Body"].read()


storage_service = StorageService()
