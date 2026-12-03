"""Financial Benchmarking Engine: ViDoRe TAT-DQA.

Evaluates ColQwen Late Interaction retrieval on complex financial tables and reports,
comparing:
  - Run A: Unquantized Baseline (Full-precision Float32 / BF16 Late Interaction MAX_SIM)
  - Run B: Binary Quantization (1-bit packed boolean embeddings in RAM + 2.0x Oversampling + Float Rescoring)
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

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.encoder import encoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_tatdqa")


def compute_dcg(relevances: List[int], k: int = 5) -> float:
    """Computes Discounted Cumulative Gain at rank k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            dcg += rel / math.log2(i + 2)
    return dcg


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
        target_fname = q["image_filename"]

        start_time = time.perf_counter()
        doc_scores = []
        for p in corpus_pages:
            p_patches = p["np_embedding"]
            score = late_interaction_maxsim(q_tokens, p_patches)
            doc_scores.append((p["image_filename"], score))

        # Rank documents descending by score
        doc_scores.sort(key=lambda x: x[1], reverse=True)
        top_5_fnames = [fname for fname, _ in doc_scores[:5]]
        latency = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(latency)

        relevances = [1 if fname == target_fname else 0 for fname in top_5_fnames]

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
        ndcg_at_5 += dcg  # IDCG is 1.0

    p50_latency = float(np.percentile(latencies_ms, 50))
    p95_latency = float(np.percentile(latencies_ms, 95))

    num_pages = len(corpus_pages)
    sample_patches = len(corpus_pages[0]["embedding"])
    # FP32: 4 bytes per dimension (128 dims)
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
    1. Pre-filter with Asymmetric Float32 query vs 1-bit document MAX_SIM to select top (top_k * oversampling) candidates.
    2. Rescore only those candidate float vectors to produce final top_k ranking.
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
        target_fname = q["image_filename"]

        start_time = time.perf_counter()

        # Step 1: Fast Asymmetric 1-bit Binary Search over full corpus
        binary_scores = []
        for p in corpus_pages:
            bin_score = asymmetric_binary_late_interaction_maxsim(q_tokens, p["pm1_embedding"])
            binary_scores.append((p, bin_score))

        binary_scores.sort(key=lambda x: x[1], reverse=True)
        top_candidates = binary_scores[:candidate_pool_size]

        # Step 2: Full-precision float rescore on the oversampled candidates
        rescored = []
        for p, _ in top_candidates:
            float_score = late_interaction_maxsim(q_tokens, p["np_embedding"])
            rescored.append((p["image_filename"], float_score))

        rescored.sort(key=lambda x: x[1], reverse=True)
        top_5_fnames = [fname for fname, _ in rescored[:5]]

        latency = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(latency)

        relevances = [1 if fname == target_fname else 0 for fname in top_5_fnames]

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
        ndcg_at_5 += dcg

    p50_latency = float(np.percentile(latencies_ms, 50))
    p95_latency = float(np.percentile(latencies_ms, 95))

    num_pages = len(corpus_pages)
    sample_patches = len(corpus_pages[0]["embedding"])
    # 1 bit per dimension = 128 / 8 = 16 bytes per patch in RAM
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
    parser = argparse.ArgumentParser(description="Evaluate ViDoRe TAT-DQA benchmark")
    parser.add_argument("--limit", type=int, default=100, help="Number of query-page pairs to evaluate (default: 100)")
    parser.add_argument("--full", action="store_true", help="Evaluate the entire dataset (1,663 pairs / ~277 pages)")
    parser.add_argument("--local", action="store_true", help="Force local Apple Silicon / CPU execution instead of Modal GPU")
    parser.add_argument("--output", type=str, default="benchmarks/results.json", help="Output path for results JSON")
    args = parser.parse_args()

    limit = None if args.full else args.limit
    encoder.use_modal = not args.local

    if args.local:
        compute_engine = f"Apple Silicon GPU ({encoder.device.upper()})"
    else:
        compute_engine = "Modal Serverless GPU (NVIDIA L4)"

    print("=" * 72)
    print("🚀 VIDORE / TAT-DQA FINANCIAL RETRIEVAL BENCHMARK")
    print(f"Dataset: vidore/tatdqa_test | Split: test")
    print(f"Evaluation Mode: {'Full Live Test (1,663 pairs)' if args.full else f'Sample Run ({limit} pairs)'}")
    print(f"Compute Engine: {compute_engine}")
    print("=" * 72)

    # 1. Load Dataset
    logger.info("Streaming 'vidore/tatdqa_test' from Hugging Face...")
    ds = load_dataset("vidore/tatdqa_test", split="test", streaming=True)

    query_page_pairs: List[Dict[str, Any]] = []
    unique_pages: Dict[str, Any] = {}

    for idx, item in enumerate(ds):
        if limit is not None and idx >= limit:
            break

        img_filename = item["image_filename"]
        query_text = item["query"]
        pil_img = item["image"].convert("RGB")

        if img_filename not in unique_pages:
            unique_pages[img_filename] = {
                "image": pil_img,
                "image_filename": img_filename,
            }

        query_page_pairs.append({
            "query": query_text,
            "image_filename": img_filename,
        })

    logger.info(f"Loaded {len(query_page_pairs)} query-page pairs across {len(unique_pages)} unique document pages.")

    # 2. Encode Unique Document Pages
    logger.info(f"Encoding {len(unique_pages)} unique pages with ColQwen2...")
    page_list = list(unique_pages.values())
    pil_images = [p["image"] for p in page_list]

    page_embeddings = encoder.encode_images(pil_images, batch_size=16 if encoder.use_modal else 4)
    for p, emb in zip(page_list, page_embeddings):
        p["embedding"] = emb
        p["np_embedding"] = np.array(emb, dtype=np.float32)
        p["bin_embedding"] = p["np_embedding"] > 0  # 1-bit quantized representation
        p["pm1_embedding"] = np.where(p["bin_embedding"], 1.0, -1.0).astype(np.float32)

    # 3. Encode Queries
    logger.info(f"Encoding {len(query_page_pairs)} text queries...")
    query_texts = [q["query"] for q in query_page_pairs]
    query_embeddings = encoder.encode_queries(query_texts, batch_size=16)
    for q, emb in zip(query_page_pairs, query_embeddings):
        q["embedding"] = emb

    # 4. Run A: Unquantized Baseline
    results_run_a = evaluate_unquantized_baseline(
        corpus_pages=page_list,
        queries=query_page_pairs,
    )

    # 5. Run B: Production Asymmetric Binary Quantization (1-bit RAM + 8.0x Oversampling + Float Rescoring)
    results_run_b = evaluate_binary_quantization_production(
        corpus_pages=page_list,
        queries=query_page_pairs,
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
        "benchmark": "vidore/tatdqa_test",
        "benchmark_number": 1,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "full" if args.full else f"sample_{limit}",
        "encoder_compute": compute_engine,
        "num_queries": len(query_page_pairs),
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

    # Save copy to benchmarks/results_tatdqa.json
    tatdqa_json_path = output_path.parent / "results_tatdqa.json"
    with open(tatdqa_json_path, "w") as f:
        json.dump(final_payload, f, indent=2)

    # Print Results Summary Table
    print("\n" + "=" * 72)
    print("📊 VIDORE TAT-DQA BENCHMARK EVALUATION RESULTS")
    print("=" * 72)
    print(f"| Metric | Run A (Unquantized Baseline) | Run B (Asymmetric Binary Quantized) | Difference |")
    print(f"| :--- | :--- | :--- | :--- |")
    print(f"| **NDCG@5** | {results_run_a['ndcg_at_5']:.4f} | {results_run_b['ndcg_at_5']:.4f} | {ndcg_delta:+.4f} |")
    print(f"| **Recall@1** | {results_run_a['recall_at_1']:.4f} | {results_run_b['recall_at_1']:.4f} | {recall1_delta:+.4f} |")
    print(f"| **Recall@3** | {results_run_a['recall_at_3']:.4f} | {results_run_b['recall_at_3']:.4f} | {recall3_delta:+.4f} |")
    print(f"| **MRR@5** | {results_run_a['mrr_at_5']:.4f} | {results_run_b['mrr_at_5']:.4f} | {(results_run_a['mrr_at_5'] - results_run_b['mrr_at_5']):+.4f} |")
    print(f"| **P50 Latency** | {results_run_a['p50_latency_ms']:.1f} ms | {results_run_b['p50_latency_ms']:.1f} ms | {(results_run_b['p50_latency_ms'] - results_run_a['p50_latency_ms']):+.1f} ms |")
    print(f"| **P95 Latency** | {results_run_a['p95_latency_ms']:.1f} ms | {results_run_b['p95_latency_ms']:.1f} ms | {(results_run_b['p95_latency_ms'] - results_run_a['p95_latency_ms']):+.1f} ms |")
    print(f"| **Index RAM** | {results_run_a['estimated_index_ram_mb']:.2f} MB | {results_run_b['estimated_index_ram_mb']:.2f} MB | **~{compression_ratio}x Reduction** |")
    print("=" * 72)
    print(f"✅ Accuracy Gate Passed (< 2% NDCG drop): {gate_passed}")
    print(f"📁 Serialized Output: {output_path} & {tatdqa_json_path}")
    print("=" * 72 + "\n")

    # Update consolidated reports and README.md
    try:
        from benchmarks.generate_report import generate_consolidated_report
        generate_consolidated_report()
    except Exception as e:
        logger.warning(f"Could not auto-generate consolidated report: {e}")


if __name__ == "__main__":
    main()
