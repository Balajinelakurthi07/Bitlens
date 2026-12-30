"""Unified ColQwen2.5 Encoder supporting Modal Serverless GPU + Local MPS/CPU fallback."""

import io
import logging
from typing import List, Optional
from PIL import Image

logger = logging.getLogger("colqwen_encoder")

from src.config import RELEASE

MODEL_NAME = RELEASE.encoder
MODAL_APP_NAME = "visrag-colqwen-encoder"
MODAL_CLASS_NAME = "ColQwenRemoteEncoder"


class UnifiedColQwenEncoder:
    def __init__(self, use_modal: bool = True):
        self.use_modal = use_modal
        self._local_model = None
        self._local_processor = None
        self._remote_cls = None

        try:
            import torch
            if torch.backends.mps.is_available():
                self.device = "mps"
            elif torch.cuda.is_available():
                self.device = "cuda"
            else:
                self.device = "cpu"
        except ImportError:
            self.device = "cpu"

    @property
    def model(self):
        return self._local_model

    @model.setter
    def model(self, value):
        self._local_model = value

    @property
    def processor(self):
        return self._local_processor

    @processor.setter
    def processor(self, value):
        self._local_processor = value

    def _get_remote_encoder(self):
        if self._remote_cls is None:
            try:
                import modal
                RemoteCls = modal.Cls.from_name(MODAL_APP_NAME, MODAL_CLASS_NAME)
                self._remote_cls = RemoteCls()
            except Exception as e:
                logger.warning(f"Modal GPU worker lookup failed ({e}). Falling back to local {self.device}...")
                return None
        return self._remote_cls

    def _ensure_local_loaded(self):
        if self._local_model is None or self._local_processor is None:
            import torch
            try:
                from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor
                model_cls = ColQwen2_5
                proc_cls = ColQwen2_5_Processor
            except ImportError:
                from colpali_engine.models import ColQwen2, ColQwen2Processor
                model_cls = ColQwen2
                proc_cls = ColQwen2Processor

            dtype = torch.float16 if self.device == "mps" else torch.float32
            logger.info(f"Loading local ColQwen on {self.device} ({dtype})...")
            self._local_processor = proc_cls.from_pretrained(MODEL_NAME)
            self._local_model = model_cls.from_pretrained(
                MODEL_NAME,
                torch_dtype=dtype,
                device_map=self.device,
            ).eval()

    @staticmethod
    def _pil_to_jpeg_bytes(images: List[Image.Image], quality: int = 90) -> List[bytes]:
        payloads: List[bytes] = []
        for img in images:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=quality)
            payloads.append(buf.getvalue())
        return payloads

    def encode_images(
        self,
        images: List[Image.Image],
        batch_size: int = 8,
        rpc_chunk_size: int = 24,
    ) -> List[List[List[float]]]:
        if not images:
            return []

        if self.use_modal:
            try:
                remote = self._get_remote_encoder()
                if remote is not None:
                    all_embeddings: List[List[List[float]]] = []
                    total = len(images)

                    for start in range(0, total, rpc_chunk_size):
                        end = min(start + rpc_chunk_size, total)
                        chunk_bytes = self._pil_to_jpeg_bytes(images[start:end])
                        logger.info(f"[Modal GPU] Encoding pages {start + 1}–{end} / {total}...")
                        chunk_embs = remote.encode_images.remote(chunk_bytes, batch_size=batch_size)
                        all_embeddings.extend(chunk_embs)

                    return all_embeddings
            except Exception as e:
                logger.warning(f"Modal GPU image encoding failed ({e}). Falling back to local {self.device}...")

        # Local fallback (MPS / CPU)
        return self._encode_images_local(images, batch_size=batch_size)

    def _encode_images_local(
        self,
        images: List[Image.Image],
        batch_size: int = 4,
    ) -> List[List[List[float]]]:
        import torch
        self._ensure_local_loaded()
        all_embeddings = []
        for i in range(0, len(images), batch_size):
            batch_imgs = images[i : i + batch_size]
            batch = self._local_processor.process_images(batch_imgs)
            if hasattr(batch, "to"):
                batch = batch.to(self.device)
            elif isinstance(batch, dict):
                batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}

            with torch.no_grad():
                embeddings = self._local_model(**batch)
                attention_mask = batch.get("attention_mask") if isinstance(batch, dict) else None

            for idx in range(embeddings.shape[0]):
                if attention_mask is not None:
                    mask = attention_mask[idx].bool().to(embeddings.device)
                    page_vecs = embeddings[idx][mask]
                else:
                    page_vecs = embeddings[idx]
                all_embeddings.append(page_vecs.cpu().float().numpy().tolist())
        return all_embeddings

    def encode_query(self, query: str) -> List[List[float]]:
        """Encodes a single text query into multi-vector token embeddings [num_tokens, 128]."""
        results = self.encode_queries([query])
        return results[0]

    def encode_queries(
        self,
        queries: List[str],
        batch_size: int = 16,
        rpc_chunk_size: int = 128,
    ) -> List[List[List[float]]]:
        if not queries:
            return []

        if self.use_modal:
            try:
                remote = self._get_remote_encoder()
                if remote is not None:
                    all_embeddings: List[List[List[float]]] = []
                    total = len(queries)

                    for start in range(0, total, rpc_chunk_size):
                        end = min(start + rpc_chunk_size, total)
                        logger.info(f"[Modal GPU] Encoding queries {start + 1}–{end} / {total}...")
                        chunk_embs = remote.encode_queries.remote(queries[start:end], batch_size=batch_size)
                        all_embeddings.extend(chunk_embs)

                    return all_embeddings
            except Exception as e:
                logger.warning(f"Modal GPU query encoding failed ({e}). Falling back to local {self.device}...")

        # Local fallback (MPS / CPU)
        return self._encode_queries_local(queries, batch_size=batch_size)

    def _encode_queries_local(
        self,
        queries: List[str],
        batch_size: int = 16,
    ) -> List[List[List[float]]]:
        import torch
        self._ensure_local_loaded()
        all_embeddings = []
        for i in range(0, len(queries), batch_size):
            batch_q = queries[i : i + batch_size]
            batch = self._local_processor.process_queries(batch_q)
            if hasattr(batch, "to"):
                batch = batch.to(self.device)
            elif isinstance(batch, dict):
                batch = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in batch.items()}

            with torch.no_grad():
                embeddings = self._local_model(**batch)
                attention_mask = batch.get("attention_mask") if isinstance(batch, dict) else None

            for idx in range(embeddings.shape[0]):
                if attention_mask is not None:
                    mask = attention_mask[idx].bool().to(embeddings.device)
                    q_vecs = embeddings[idx][mask]
                else:
                    q_vecs = embeddings[idx]
                all_embeddings.append(q_vecs.cpu().float().numpy().tolist())
        return all_embeddings


# Aliases & singleton instance imported across codebase
ColQwenEncoder = UnifiedColQwenEncoder
encoder = UnifiedColQwenEncoder(use_modal=True)
