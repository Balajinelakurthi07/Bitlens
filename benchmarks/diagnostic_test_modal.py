"""Verification Script: Test Modal Serverless L4 GPU Worker Connectivity & Inference.

Usage:
    .venv/bin/python tests/test_modal.py
"""

import io
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_modal_worker():
    print("=" * 70)
    print("🧪 MODAL GPU WORKER DIAGNOSTIC & CONNECTIVITY TEST")
    print("=" * 70)

    try:
        import modal
        print("✅ Modal SDK is installed.")
    except ImportError:
        print("❌ Modal SDK not found. Install via `pip install modal`.")
        sys.exit(1)

    print("📡 Connecting to deployed Modal app: 'visrag-colqwen-encoder'...")
    try:
        remote_cls = modal.Cls.from_name("visrag-colqwen-encoder", "ColQwenRemoteEncoder")
        worker = remote_cls()
        print("✅ Successfully hydrated remote class 'ColQwenRemoteEncoder'!")
    except Exception as e:
        print(f"❌ Failed to hydrate Modal worker: {e}")
        print("👉 Did you deploy it first? Run: `.venv/bin/modal deploy src/modal_encoder.py`")
        sys.exit(1)

    # 1. Test Query Encoding
    print("\n[Step 1/2] Testing remote query encoding on NVIDIA L4 GPU...")
    test_queries = [
        "What is the total revenue for FY2023?",
        "Compare net operating margin across business units.",
    ]
    t0 = time.perf_counter()
    try:
        q_embs = worker.encode_queries.remote(test_queries)
        q_time = (time.perf_counter() - t0) * 1000.0
        print(f"✅ Queries encoded in {q_time:.1f} ms!")
        for idx, emb in enumerate(q_embs):
            print(f"   - Query {idx+1}: {len(emb)} tokens x {len(emb[0])} dimensions")
    except Exception as e:
        print(f"❌ Remote query encoding failed: {e}")
        sys.exit(1)

    # 2. Test Image Encoding
    print("\n[Step 2/2] Testing remote image encoding on NVIDIA L4 GPU...")
    img = Image.new("RGB", (400, 300), color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    draw.rectangle([50, 50, 350, 150], fill=(20, 80, 160), outline=(0, 0, 0))
    draw.text((60, 70), "Financial Statement Sample", fill=(255, 255, 255))

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    img_bytes = buf.getvalue()

    t0 = time.perf_counter()
    try:
        img_embs = worker.encode_images.remote([img_bytes])
        img_time = (time.perf_counter() - t0) * 1000.0
        print(f"✅ Image encoded in {img_time:.1f} ms!")
        print(f"   - Image 1: {len(img_embs[0])} patches x {len(img_embs[0][0])} dimensions")
    except Exception as e:
        print(f"❌ Remote image encoding failed: {e}")
        sys.exit(1)

    print("\n" + "=" * 70)
    print("🎉 ALL MODAL SERVERLESS GPU TESTS PASSED CLEANLY!")
    print("=" * 70)


if __name__ == "__main__":
    test_modal_worker()
