"""Serverless Modal GPU worker for ColQwen2.5 late-interaction encoding."""

import io
import logging
from typing import List
import modal

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("modal_encoder")

MODEL_NAME = "vidore/colqwen2.5-v0.2"
HF_CACHE_DIR = "/root/.cache/huggingface"

# Persistent volume so model weights (~6 GB) are downloaded only once
hf_volume = modal.Volume.from_name("hf-hub-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "transformers>=4.45.0",
        "colpali-engine>=0.3.4",
        "pillow>=10.0.0",
        "hf_transfer>=0.1.8",
        "accelerate>=0.33.0",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": HF_CACHE_DIR,
    })
)

app = modal.App("visrag-colqwen-encoder")


@app.cls(
    
    # Automatic GPU fallback: claims whichever GPU has immediate capacity
    image=image,
    gpu=["L4", "A10G", "L40S", "T4"],  # Best price/perf first -> T4 safety net last
    volumes={HF_CACHE_DIR: hf_volume},
    enable_memory_snapshot=True,       # Snapshots Python/PyTorch/CUDA state for sub-2s restores
    startup_timeout=180,               # Fails fast (3 min) instead of hanging 15 min if all GPUs stall
    scaledown_window=300,              # Keeps warm container alive 5 min between benchmark runs
    timeout=900,
)
class ColQwenRemoteEncoder:
    @modal.enter()
    def load_model(self):
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        gpu_name = torch.cuda.get_device_name(0)
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        print(f"Loading '{MODEL_NAME}' on {gpu_name} ({self.dtype})...")

        self.processor = ColQwen2_5_Processor.from_pretrained(MODEL_NAME)
        self.model = ColQwen2_5.from_pretrained(
            MODEL_NAME,
            torch_dtype=self.dtype,
            device_map="cuda",
            mask_non_image_embeddings=True,  # <-- ADDED: ignores non-visual prompt tokens on pages
        ).eval()

        hf_volume.commit()
        print(f"ColQwen2.5 ready on {gpu_name} ({self.dtype}).")

    @modal.method()
    def encode_images(self, image_bytes_list: List[bytes], batch_size: int = 8) -> List[List[List[float]]]:
        import torch
        from PIL import Image

        if not image_bytes_list:
            return []

        all_embeddings: List[List[List[float]]] = []
        for i in range(0, len(image_bytes_list), batch_size):
            chunk_bytes = image_bytes_list[i : i + batch_size]
            pil_images = [Image.open(io.BytesIO(b)).convert("RGB") for b in chunk_bytes]

            batch = self.processor.process_images(pil_images).to("cuda")
            with torch.no_grad():
                embeddings = self.model(**batch)

            attention_mask = batch.get("attention_mask")  # <-- ADDED
            for idx in range(embeddings.shape[0]):
                if attention_mask is not None:  # <-- ADDED: strip <pad> tokens
                    mask = attention_mask[idx].bool().to(embeddings.device)
                    clean_emb = embeddings[idx][mask]
                else:
                    clean_emb = embeddings[idx]
                all_embeddings.append(clean_emb.cpu().float().numpy().tolist())

            del batch, embeddings, pil_images
            torch.cuda.empty_cache()

        return all_embeddings

    @modal.method()
    def encode_queries(self, queries: List[str], batch_size: int = 16) -> List[List[List[float]]]:
        import torch

        if not queries:
            return []

        all_embeddings: List[List[List[float]]] = []
        for i in range(0, len(queries), batch_size):
            chunk_queries = queries[i : i + batch_size]
            batch = self.processor.process_queries(chunk_queries).to("cuda")
            with torch.no_grad():
                embeddings = self.model(**batch)

            attention_mask = batch.get("attention_mask")  # <-- ADDED
            for idx in range(embeddings.shape[0]):
                if attention_mask is not None:  # <-- ADDED: strip <pad> tokens
                    mask = attention_mask[idx].bool().to(embeddings.device)
                    clean_emb = embeddings[idx][mask]
                else:
                    clean_emb = embeddings[idx]
                all_embeddings.append(clean_emb.cpu().float().numpy().tolist())

            del batch, embeddings
            torch.cuda.empty_cache()

        return all_embeddings