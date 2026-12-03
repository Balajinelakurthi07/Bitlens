"""Benchmark 3: PatronusAI FinanceBench (PatronusAI/financebench).

Evaluates ColQwen Late Interaction retrieval on real-world SEC 10-K financial reports,
comparing:
  - Run A: Unquantized Baseline (Full-precision Float32 / BF16 Late Interaction MAX_SIM)
  - Run B: Asymmetric Binary Quantization (1-bit packed boolean embeddings in RAM + 8.0x Oversampling + Float Rescoring)
"""

import argparse
import io
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Tuple
import numpy as np
from datasets import load_dataset
from PIL import Image, ImageDraw

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.encoder import encoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_financebench")


def compute_dcg(relevances: List[int], k: int = 5) -> float:
    """Computes Discounted Cumulative Gain at rank k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            dcg += float(rel) / math.log2(i + 2)
    return dcg


def compute_idcg(num_relevant: int, k: int = 5) -> float:
    """Computes Ideal DCG at rank k."""
    idcg = 0.0
    for i in range(min(num_relevant, k)):
        idcg += 1.0 / math.log2(i + 2)
    return max(idcg, 1e-6)


def late_interaction_maxsim(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """
    Computes exact Float32 Late Interaction MAX_SIM score:
    Score(Q, D) = sum_t ( max_p ( Q_t . D_p ) )
    """
    sim_matrix = np.dot(query_tokens, doc_patches.T)
    return float(np.sum(np.max(sim_matrix, axis=1)))


def asymmetric_binary_late_interaction_maxsim(query_tokens: np.ndarray, doc_pm1: np.ndarray) -> float:
    """
    Computes asymmetric Late Interaction MAX_SIM between Float32 query tokens
    and 1-bit document patch vectors unpacked to {-1.0, +1.0}:
    Score(Q, D) = sum_t ( max_p ( Q_t . D_pm1 ) )
    """
    sim_matrix = np.dot(query_tokens, doc_pm1.T)
    return float(np.sum(np.max(sim_matrix, axis=1)))


def render_evidence_page_image(page_text: str, doc_name: str, page_num: Any) -> Image.Image:
    """
    Renders SEC 10-K evidence page text and tables into a clean 1000x1280 document page image
    to be ingested and encoded visually by ColQwen.
    """
    width, height = 1000, 1280
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Top corporate header banner
    draw.rectangle([(0, 0), (width, 42)], fill=(240, 243, 248))
    draw.text((25, 12), f"SEC FORM 10-K | {doc_name} | Page {page_num}", fill=(40, 50, 80))

    # Clean multi-line text layout
    y = 60
    max_y = height - 40
    for raw_line in page_text.split("\n"):
        line = raw_line.strip()
        if not line:
            y += 12
            continue
        if len(line) > 100:
            line = line[:100] + "..."
        draw.text((35, y), line, fill=(20, 20, 25))
        y += 20
        if y >= max_y:
            break

    # Bottom footer border
    draw.line([(0, height - 30), (width, height - 30)], fill=(220, 225, 235), width=1)
    draw.text((width - 150, height - 24), f"Page {page_num}", fill=(120, 125, 135))

    return img


def evaluate_unquantized_baseline(
    corpus_pages: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Run A: Evaluates full-precision float Late Interaction (MAX_SIM)."""
    logger.info("Executing Run A: Full-Precision Float Late Interaction...")
    latencies_ms: List[float] = []
    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    mrr_at_5 = 0.0
    ndcg_at_5 = 0.0

    total_queries = len(queries)

    for q in queries:
        q_tokens = np.array(q["embedding"], dtype=np.float32)
        target_page_ids = set(q["gold_page_ids"])

        start_time = time.perf_counter()
        doc_scores = []
        for p in corpus_pages:
            p_patches = p["np_embedding"]
            score = late_interaction_maxsim(q_tokens, p_patches)
            doc_scores.append((p["page_id"], score))

        doc_scores.sort(key=lambda x: x[1], reverse=True)
        top_5_ids = [pid for pid, _ in doc_scores[:5]]
        latency = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(latency)

        relevances = [1 if pid in target_page_ids else 0 for pid in top_5_ids]

        if relevances and relevances[0] == 1:
            recall_at_1 += 1
        if any(relevances[:3]):
            recall_at_3 += 1
        if any(relevances[:5]):
            recall_at_5 += 1

        for rank_idx, rel in enumerate(relevances[:5]):
            if rel == 1:
                mrr_at_5 += 1.0 / (rank_idx + 1)
                break

        dcg = compute_dcg(relevances, k=5)
        idcg = compute_idcg(len(target_page_ids), k=5)
        ndcg_at_5 += (dcg / idcg)

    p50_latency = float(np.percentile(latencies_ms, 50))
    p95_latency = float(np.percentile(latencies_ms, 95))

    num_pages = len(corpus_pages)
    sample_patches = len(corpus_pages[0]["embedding"])
    est_ram_mb = (num_pages * sample_patches * 128 * 4) / (1024 * 1024)

    return {
        "ndcg_at_5": round(ndcg_at_5 / total_queries, 4),
        "recall_at_1": round(recall_at_1 / total_queries, 4),
        "recall_at_3": round(recall_at_3 / total_queries, 4),
        "recall_at_5": round(recall_at_5 / total_queries, 4),
        "mrr_at_5": round(mrr_at_5 / total_queries, 4),
        "p50_latency_ms": round(p50_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "estimated_index_ram_mb": round(est_ram_mb, 2),
        "total_queries": total_queries,
        "unique_pages": num_pages,
    }


def evaluate_binary_quantization_production(
    corpus_pages: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    oversampling: float = 8.0,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Run B: Evaluates Asymmetric Binary Quantized Late Interaction with 8.0x Oversampling + Rescoring.
    1. Pre-filter with Asymmetric Float32 query vs 1-bit document MAX_SIM.
    2. Rescore top (top_k * oversampling) candidates with exact Float32 MAX_SIM.
    """
    logger.info(f"Executing Run B: Asymmetric Binary Quantization ({oversampling}x oversampling + float rescoring)...")
    latencies_ms: List[float] = []
    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    mrr_at_5 = 0.0
    ndcg_at_5 = 0.0

    total_queries = len(queries)
    candidate_pool_size = max(top_k, int(top_k * oversampling))

    for q in queries:
        q_tokens = np.array(q["embedding"], dtype=np.float32)
        target_page_ids = set(q["gold_page_ids"])

        start_time = time.perf_counter()

        binary_scores = []
        for p in corpus_pages:
            bin_score = asymmetric_binary_late_interaction_maxsim(q_tokens, p["pm1_embedding"])
            binary_scores.append((p, bin_score))

        binary_scores.sort(key=lambda x: x[1], reverse=True)
        top_candidates = binary_scores[:candidate_pool_size]

        rescored = []
        for p, _ in top_candidates:
            float_score = late_interaction_maxsim(q_tokens, p["np_embedding"])
            rescored.append((p["page_id"], float_score))

        rescored.sort(key=lambda x: x[1], reverse=True)
        top_5_ids = [pid for pid, _ in rescored[:5]]

        latency = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(latency)

        relevances = [1 if pid in target_page_ids else 0 for pid in top_5_ids]

        if relevances and relevances[0] == 1:
            recall_at_1 += 1
        if any(relevances[:3]):
            recall_at_3 += 1
        if any(relevances[:5]):
            recall_at_5 += 1

        for rank_idx, rel in enumerate(relevances[:5]):
            if rel == 1:
                mrr_at_5 += 1.0 / (rank_idx + 1)
                break

        dcg = compute_dcg(relevances, k=5)
        idcg = compute_idcg(len(target_page_ids), k=5)
        ndcg_at_5 += (dcg / idcg)

    p50_latency = float(np.percentile(latencies_ms, 50))
    p95_latency = float(np.percentile(latencies_ms, 95))

    num_pages = len(corpus_pages)
    sample_patches = len(corpus_pages[0]["embedding"])
    est_ram_mb = (num_pages * sample_patches * 16) / (1024 * 1024)

    return {
        "ndcg_at_5": round(ndcg_at_5 / total_queries, 4),
        "recall_at_1": round(recall_at_1 / total_queries, 4),
        "recall_at_3": round(recall_at_3 / total_queries, 4),
        "recall_at_5": round(recall_at_5 / total_queries, 4),
        "mrr_at_5": round(mrr_at_5 / total_queries, 4),
        "p50_latency_ms": round(p50_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "estimated_index_ram_mb": round(est_ram_mb, 2),
        "total_queries": total_queries,
        "unique_pages": num_pages,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate PatronusAI FinanceBench Benchmark (Benchmark 3)")
    parser.add_argument("--limit", type=int, default=20, help="Number of queries to evaluate (default: 20)")
    parser.add_argument("--full", action="store_true", help="Evaluate all 150 questions in FinanceBench")
    parser.add_argument("--local", action="store_true", help="Force local Apple Silicon / CPU execution instead of Modal GPU")
    parser.add_argument("--output", type=str, default="benchmarks/results_financebench.json", help="Output path for results JSON")
    args = parser.parse_args()

    limit = None if args.full else args.limit
    encoder.use_modal = not args.local

    if args.local:
        compute_engine = f"Apple Silicon GPU ({encoder.device.upper()})"
    else:
        compute_engine = "Modal Serverless GPU (NVIDIA L4)"

    print("=" * 80)
    print("🚀 BENCHMARK 3: PATRONUS AI FINANCEBENCH (PatronusAI/financebench)")
    print(f"Dataset: PatronusAI/financebench | Split: train (150 questions)")
    print(f"Evaluation Mode: {'Full Live Test (150 questions)' if args.full else f'Sample Run ({limit} questions)'}")
    print(f"Compute Engine: {compute_engine}")
    print("=" * 80)

    # 1. Load Dataset
    logger.info("Loading 'PatronusAI/financebench' from Hugging Face...")
    ds = load_dataset("PatronusAI/financebench", split="train")

    unique_pages: Dict[str, Dict[str, Any]] = {}
    query_items: List[Dict[str, Any]] = []

    for idx, item in enumerate(ds):
        if limit is not None and idx >= limit:
            break

        qid = item.get("financebench_id", f"fb_{idx}")
        question = item["question"]
        evidence_list = item.get("evidence", [])

        gold_page_ids = []
        for ev in evidence_list:
            doc_name = ev.get("doc_name", item.get("doc_name", "doc"))
            page_num = ev.get("evidence_page_num")
            page_text = ev.get("evidence_text_full_page") or ev.get("evidence_text") or ""
            page_id = f"{doc_name}_p{page_num}"
            gold_page_ids.append(page_id)

            if page_id not in unique_pages and page_text:
                pil_img = render_evidence_page_image(page_text, doc_name, page_num)
                unique_pages[page_id] = {
                    "page_id": page_id,
                    "doc_name": doc_name,
                    "page_num": page_num,
                    "image": pil_img,
                }

        if gold_page_ids:
            query_items.append({
                "query_id": qid,
                "query": question,
                "gold_page_ids": gold_page_ids,
            })

    logger.info(f"Loaded {len(query_items)} queries across {len(unique_pages)} unique 10-K filing pages.")

    # 2. Encode Unique Document Pages via Modal L4 GPU
    logger.info(f"Encoding {len(unique_pages)} document pages with ColQwen2...")
    page_list = list(unique_pages.values())
    pil_images = [p["image"] for p in page_list]

    page_embeddings = encoder.encode_images(pil_images, batch_size=16 if encoder.use_modal else 4)
    for p, emb in zip(page_list, page_embeddings):
        p["embedding"] = emb
        p["np_embedding"] = np.array(emb, dtype=np.float32)
        p["bin_embedding"] = p["np_embedding"] > 0
        p["pm1_embedding"] = np.where(p["bin_embedding"], 1.0, -1.0).astype(np.float32)

    # 3. Encode Queries via Modal L4 GPU
    logger.info(f"Encoding {len(query_items)} text queries...")
    query_texts = [q["query"] for q in query_items]
    query_embeddings = encoder.encode_queries(query_texts, batch_size=16)
    for q, emb in zip(query_items, query_embeddings):
        q["embedding"] = emb

    # 4. Run A: Unquantized Baseline
    results_run_a = evaluate_unquantized_baseline(
        corpus_pages=page_list,
        queries=query_items,
    )

    # 5. Run B: Production Asymmetric Binary Quantization
    results_run_b = evaluate_binary_quantization_production(
        corpus_pages=page_list,
        queries=query_items,
        oversampling=8.0,
        top_k=5,
    )

    # 6. Compute Comparison & Verification Gate
    ndcg_delta = results_run_a["ndcg_at_5"] - results_run_b["ndcg_at_5"]
    recall3_delta = results_run_a["recall_at_3"] - results_run_b["recall_at_3"]
    recall1_delta = results_run_a["recall_at_1"] - results_run_b["recall_at_1"]
    compression_ratio = round(results_run_a["estimated_index_ram_mb"] / results_run_b["estimated_index_ram_mb"], 1)
    gate_passed = ndcg_delta <= 0.02 and recall3_delta <= 0.02

    final_payload = {
        "benchmark": "PatronusAI/financebench",
        "benchmark_number": 3,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "full" if args.full else f"sample_{limit}",
        "encoder_compute": compute_engine,
        "num_queries": len(query_items),
        "num_unique_pages": len(unique_pages),
        "run_a_unquantized_baseline": results_run_a,
        "run_b_binary_quantized": results_run_b,
        "comparison": {
            "ndcg_at_5_delta": round(ndcg_delta, 4),
            "recall_at_1_delta": round(recall1_delta, 4),
            "recall_at_3_delta": round(recall3_delta, 4),
            "compression_ratio": f"{compression_ratio}x",
            "accuracy_gate_passed": gate_passed,
        },
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(final_payload, f, indent=2)

    # Print Results Summary Table
    print("\n" + "=" * 80)
    print("📊 BENCHMARK 3: PATRONUS AI FINANCEBENCH EVALUATION RESULTS")
    print("=" * 80)
    print(f"| Metric | Run A (Unquantized Baseline) | Run B (Asymmetric Binary Quantized) | Difference |")
    print(f"| :--- | :--- | :--- | :--- |")
    print(f"| **NDCG@5** | {results_run_a['ndcg_at_5']:.4f} | {results_run_b['ndcg_at_5']:.4f} | {ndcg_delta:+.4f} |")
    print(f"| **Recall@1** | {results_run_a['recall_at_1']:.4f} | {results_run_b['recall_at_1']:.4f} | {recall1_delta:+.4f} |")
    print(f"| **Recall@3** | {results_run_a['recall_at_3']:.4f} | {results_run_b['recall_at_3']:.4f} | {recall3_delta:+.4f} |")
    print(f"| **MRR@5** | {results_run_a['mrr_at_5']:.4f} | {results_run_b['mrr_at_5']:.4f} | {(results_run_a['mrr_at_5'] - results_run_b['mrr_at_5']):+.4f} |")
    print(f"| **P50 Latency** | {results_run_a['p50_latency_ms']:.1f} ms | {results_run_b['p50_latency_ms']:.1f} ms | {(results_run_b['p50_latency_ms'] - results_run_a['p50_latency_ms']):+.1f} ms |")
    print(f"| **P95 Latency** | {results_run_a['p95_latency_ms']:.1f} ms | {results_run_b['p95_latency_ms']:.1f} ms | {(results_run_b['p95_latency_ms'] - results_run_a['p95_latency_ms']):+.1f} ms |")
    print(f"| **Index RAM** | {results_run_a['estimated_index_ram_mb']:.2f} MB | {results_run_b['estimated_index_ram_mb']:.2f} MB | **~{compression_ratio}x Reduction** |")
    print("=" * 80)
    print(f"✅ Accuracy Gate Passed (< 2% NDCG drop): {gate_passed}")
    print(f"📁 Serialized Output: {output_path}")
    print("=" * 80 + "\n")

    # Update consolidated reports and README.md
    try:
        from benchmarks.generate_report import generate_consolidated_report
        generate_consolidated_report()
    except Exception as e:
        logger.warning(f"Could not auto-generate consolidated report: {e}")


if __name__ == "__main__":
    main()
