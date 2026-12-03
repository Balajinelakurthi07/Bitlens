"""Benchmark 2: ViDoRe v3 English Finance Benchmark (vidore/vidore_v3_finance_en).

Evaluates ColQwen Late Interaction retrieval on complex financial documents (10-K, 10-Q, earnings reports):
  - Run A: Unquantized Baseline (Full-precision Float32 / BF16 Late Interaction MAX_SIM)
  - Run B: Binary Quantization (1-bit RAM boolean embeddings + 2.0x Oversampling + Float Rescoring)
  - Multi-Page 10-K Ablation: Neighbor-Page Expansion [N-1, N, N+1] vs Single-Page Retrieval
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple
import numpy as np
from datasets import load_dataset

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.encoder import encoder

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_vidore_v3")


def compute_dcg(relevances: List[int], k: int = 5) -> float:
    """Computes Discounted Cumulative Gain at rank k."""
    dcg = 0.0
    for i, rel in enumerate(relevances[:k]):
        if rel > 0:
            dcg += float(rel) / math.log2(i + 2)
    return dcg


def compute_idcg_graded(gold_scores: Dict[str, int], k: int = 5) -> float:
    """
    Computes Ideal DCG at rank k for graded relevance.
    Sorts all positive gold relevance scores descending to find maximum possible DCG.
    """
    sorted_scores = sorted(gold_scores.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(sorted_scores):
        if rel > 0:
            idcg += float(rel) / math.log2(i + 2)
    return max(idcg, 1e-6)


def late_interaction_maxsim(query_tokens: np.ndarray, doc_patches: np.ndarray) -> float:
    """Computes exact Float32 Late Interaction MAX_SIM score."""
    sim_matrix = np.dot(query_tokens, doc_patches.T)
    return float(np.sum(np.max(sim_matrix, axis=1)))


def asymmetric_binary_late_interaction_maxsim(query_tokens: np.ndarray, doc_pm1: np.ndarray) -> float:
    """Computes asymmetric Late Interaction MAX_SIM between Float32 query tokens and 1-bit doc patches."""
    sim_matrix = np.dot(query_tokens, doc_pm1.T)
    return float(np.sum(np.max(sim_matrix, axis=1)))


def evaluate_unquantized_baseline(
    corpus_pages: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    doc_page_to_cid: Dict[Tuple[str, int], str],
) -> Dict[str, Any]:
    """Run A: Evaluates full-precision float Late Interaction (MAX_SIM) + Neighbor Expansion."""
    logger.info("Executing Run A: Full-Precision Float Late Interaction...")
    latencies_ms: List[float] = []
    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    recall_at_5_expanded = 0
    mrr_at_5 = 0.0
    ndcg_at_5 = 0.0

    total_queries = len(queries)
    page_by_cid = {p["corpus_id"]: p for p in corpus_pages}

    for q in queries:
        q_tokens = np.array(q["embedding"], dtype=np.float32)
        gold_scores: Dict[str, int] = q["gold_scores"]

        start_time = time.perf_counter()
        doc_scores = []
        for p in corpus_pages:
            score = late_interaction_maxsim(q_tokens, p["np_embedding"])
            doc_scores.append((p["corpus_id"], score))

        doc_scores.sort(key=lambda x: x[1], reverse=True)
        top_5_ids = [cid for cid, _ in doc_scores[:5]]
        latency = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(latency)

        relevances = [gold_scores.get(cid, 0) for cid in top_5_ids]

        if relevances and relevances[0] > 0:
            recall_at_1 += 1
        if any(r > 0 for r in relevances[:3]):
            recall_at_3 += 1
        if any(r > 0 for r in relevances[:5]):
            recall_at_5 += 1

        for rank_idx, rel in enumerate(relevances[:5]):
            if rel > 0:
                mrr_at_5 += 1.0 / (rank_idx + 1)
                break

        dcg = compute_dcg(relevances, k=5)
        idcg = compute_idcg_graded(gold_scores, k=5)
        ndcg_at_5 += min(dcg / idcg, 1.0)

        # Neighbor-Page Expansion ablation [N-1, N, N+1]
        expanded_ids: Set[str] = set()
        for cid in top_5_ids:
            expanded_ids.add(cid)
            p_obj = page_by_cid.get(cid)
            if p_obj and p_obj.get("doc_id") and p_obj.get("page_num") is not None:
                d_id = p_obj["doc_id"]
                p_num = p_obj["page_num"]
                prev_cid = doc_page_to_cid.get((d_id, p_num - 1))
                next_cid = doc_page_to_cid.get((d_id, p_num + 1))
                if prev_cid:
                    expanded_ids.add(prev_cid)
                if next_cid:
                    expanded_ids.add(next_cid)

        if any(cid in gold_scores for cid in expanded_ids):
            recall_at_5_expanded += 1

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
        "recall_at_5_expanded": round(recall_at_5_expanded / total_queries, 4),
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
    doc_page_to_cid: Dict[Tuple[str, int], str],
    oversampling: float = 8.0,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Run B: Evaluates Asymmetric Binary Quantized Late Interaction + 8.0x Oversampling + Rescoring + Neighbor Expansion."""
    logger.info(f"Executing Run B: Asymmetric Binary Quantization ({oversampling}x oversampling + float rescoring)...")
    latencies_ms: List[float] = []
    recall_at_1 = 0
    recall_at_3 = 0
    recall_at_5 = 0
    recall_at_5_expanded = 0
    mrr_at_5 = 0.0
    ndcg_at_5 = 0.0

    total_queries = len(queries)
    candidate_pool_size = max(top_k, int(top_k * oversampling))
    page_by_cid = {p["corpus_id"]: p for p in corpus_pages}

    for q in queries:
        q_tokens = np.array(q["embedding"], dtype=np.float32)
        gold_scores: Dict[str, int] = q["gold_scores"]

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
            rescored.append((p["corpus_id"], float_score))

        rescored.sort(key=lambda x: x[1], reverse=True)
        top_5_ids = [cid for cid, _ in rescored[:5]]

        latency = (time.perf_counter() - start_time) * 1000.0
        latencies_ms.append(latency)

        relevances = [gold_scores.get(cid, 0) for cid in top_5_ids]

        if relevances and relevances[0] > 0:
            recall_at_1 += 1
        if any(r > 0 for r in relevances[:3]):
            recall_at_3 += 1
        if any(r > 0 for r in relevances[:5]):
            recall_at_5 += 1

        for rank_idx, rel in enumerate(relevances[:5]):
            if rel > 0:
                mrr_at_5 += 1.0 / (rank_idx + 1)
                break

        dcg = compute_dcg(relevances, k=5)
        idcg = compute_idcg_graded(gold_scores, k=5)
        ndcg_at_5 += min(dcg / idcg, 1.0)

        # Neighbor-Page Expansion ablation [N-1, N, N+1]
        expanded_ids: Set[str] = set()
        for cid in top_5_ids:
            expanded_ids.add(cid)
            p_obj = page_by_cid.get(cid)
            if p_obj and p_obj.get("doc_id") and p_obj.get("page_num") is not None:
                d_id = p_obj["doc_id"]
                p_num = p_obj["page_num"]
                prev_cid = doc_page_to_cid.get((d_id, p_num - 1))
                next_cid = doc_page_to_cid.get((d_id, p_num + 1))
                if prev_cid:
                    expanded_ids.add(prev_cid)
                if next_cid:
                    expanded_ids.add(next_cid)

        if any(cid in gold_scores for cid in expanded_ids):
            recall_at_5_expanded += 1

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
        "recall_at_5_expanded": round(recall_at_5_expanded / total_queries, 4),
        "mrr_at_5": round(mrr_at_5 / total_queries, 4),
        "p50_latency_ms": round(p50_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "estimated_index_ram_mb": round(est_ram_mb, 2),
        "total_queries": total_queries,
        "unique_pages": num_pages,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate ViDoRe v3 English Finance Benchmark (Benchmark 2)")
    parser.add_argument("--limit", type=int, default=50, help="Number of queries to evaluate (default: 50)")
    parser.add_argument("--full", action="store_true", help="Evaluate all available queries")
    parser.add_argument("--local", action="store_true", help="Force local Apple Silicon / CPU execution instead of Modal GPU")
    parser.add_argument("--output", type=str, default="benchmarks/results_vidore_v3.json", help="Output JSON path")
    args = parser.parse_args()

    limit = None if args.full else args.limit
    encoder.use_modal = not args.local

    if args.local:
        compute_engine = f"Apple Silicon GPU ({encoder.device.upper()})"
    else:
        compute_engine = "Modal Serverless GPU (NVIDIA L4)"

    print("=" * 80)
    print("🚀 BENCHMARK 2: VIDORE V3 ENGLISH FINANCE (vidore/vidore_v3_finance_en)")
    print(f"Dataset: vidore/vidore_v3_finance_en | Split: test")
    print(f"Evaluation Mode: {'Full Live Test' if args.full else f'Sample Run ({limit} queries)'}")
    print(f"Compute Engine: {compute_engine}")
    print("=" * 80)

    # 1. Load Qrels with positive score filtering and string IDs
    logger.info("1. Streaming Qrels from 'vidore/vidore_v3_finance_en'...")
    qrels_ds = load_dataset("vidore/vidore_v3_finance_en", "qrels", split="test")

    query_to_corpus: Dict[str, Dict[str, int]] = {}
    for item in qrels_ds:
        score = int(item.get("score", 1))
        if score <= 0:
            continue
        qid = str(item["query_id"])
        cid = str(item["corpus_id"])
        if qid not in query_to_corpus:
            query_to_corpus[qid] = {}
        query_to_corpus[qid][cid] = score

    logger.info(f"   Indexed positive relevance for {len(query_to_corpus)} queries.")

    # 2. Stream Corpus Pages
    logger.info("2. Streaming Corpus pages from 'vidore/vidore_v3_finance_en'...")
    corpus_ds = load_dataset("vidore/vidore_v3_finance_en", "corpus", split="test", streaming=True)
    corpus_pages: Dict[str, Dict[str, Any]] = {}
    doc_page_to_cid: Dict[Tuple[str, int], str] = {}

    target_query_ids: Set[str] = set()

    for item in corpus_ds:
        cid = str(item["corpus_id"])
        doc_id = str(item.get("doc_id", ""))
        page_num = item.get("page_number_in_doc")

        if doc_id and page_num is not None:
            doc_page_to_cid[(doc_id, int(page_num))] = cid

        pil_img = item["image"].convert("RGB")
        corpus_pages[cid] = {
            "corpus_id": cid,
            "image": pil_img,
            "doc_id": doc_id,
            "page_num": int(page_num) if page_num is not None else None,
        }

        # Check queries that have at least one gold page in the loaded corpus
        covered_qids = [
            qid for qid, gold in query_to_corpus.items()
            if any(c in corpus_pages for c in gold)
        ]

        if limit is not None:
            # We want at least `limit` queries and at least 25 corpus pages for a rich distractor set
            if len(covered_qids) >= limit and len(corpus_pages) >= 25:
                target_query_ids = set(covered_qids[:limit])
                break
        else:
            # Full mode: continue until end of dataset
            pass

    if limit is None:
        target_query_ids = set(query_to_corpus.keys())

    logger.info(f"   Loaded {len(corpus_pages)} corpus pages covering {len(target_query_ids)} queries.")

    # 3. Stream Queries
    logger.info("3. Loading Query texts...")
    queries_ds = load_dataset("vidore/vidore_v3_finance_en", "queries", split="test")
    query_items: List[Dict[str, Any]] = []

    for item in queries_ds:
        qid = str(item["query_id"])
        if qid in target_query_ids:
            query_items.append({
                "query_id": qid,
                "query": item["query"],
                "gold_scores": query_to_corpus[qid],
            })
            if len(query_items) >= len(target_query_ids):
                break

    logger.info(f"   Loaded {len(query_items)} queries for evaluation.")

    # 4. Batch Encode Corpus Pages via Modal L4 GPU
    logger.info(f"4. Encoding {len(corpus_pages)} document pages with ColQwen2...")
    page_list = list(corpus_pages.values())
    pil_images = [p["image"] for p in page_list]

    page_embeddings = encoder.encode_images(pil_images, batch_size=16 if encoder.use_modal else 4)
    for p, emb in zip(page_list, page_embeddings):
        p["embedding"] = emb
        p["np_embedding"] = np.array(emb, dtype=np.float32)
        p["bin_embedding"] = p["np_embedding"] > 0
        p["pm1_embedding"] = np.where(p["bin_embedding"], 1.0, -1.0).astype(np.float32)

    # 5. Batch Encode Queries via Modal L4 GPU
    logger.info(f"5. Encoding {len(query_items)} text queries...")
    query_texts = [q["query"] for q in query_items]
    query_embeddings = encoder.encode_queries(query_texts, batch_size=16)
    for q, emb in zip(query_items, query_embeddings):
        q["embedding"] = emb

    # 6. Run A: Unquantized Baseline
    results_run_a = evaluate_unquantized_baseline(
        corpus_pages=page_list,
        queries=query_items,
        doc_page_to_cid=doc_page_to_cid,
    )

    # 7. Run B: Production Asymmetric Binary Quantization
    results_run_b = evaluate_binary_quantization_production(
        corpus_pages=page_list,
        queries=query_items,
        doc_page_to_cid=doc_page_to_cid,
        oversampling=8.0,
        top_k=5,
    )

    # 8. Comparison Metrics & Output
    ndcg_delta = results_run_a["ndcg_at_5"] - results_run_b["ndcg_at_5"]
    recall3_delta = results_run_a["recall_at_3"] - results_run_b["recall_at_3"]
    recall1_delta = results_run_a["recall_at_1"] - results_run_b["recall_at_1"]
    compression_ratio = round(results_run_a["estimated_index_ram_mb"] / results_run_b["estimated_index_ram_mb"], 1)
    gate_passed = ndcg_delta <= 0.02 and recall3_delta <= 0.02
    expansion_boost_a = results_run_a["recall_at_5_expanded"] - results_run_a["recall_at_5"]
    expansion_boost_b = results_run_b["recall_at_5_expanded"] - results_run_b["recall_at_5"]

    final_payload = {
        "benchmark": "vidore/vidore_v3_finance_en",
        "benchmark_number": 2,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mode": "full" if args.full else f"sample_{limit}",
        "encoder_compute": compute_engine,
        "num_queries": len(query_items),
        "num_corpus_pages": len(page_list),
        "neighbor_expansion_boost": {
            "run_a_expansion_delta": round(expansion_boost_a, 4),
            "run_b_expansion_delta": round(expansion_boost_b, 4),
        },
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

    # Print Results Table
    print("\n" + "=" * 80)
    print("📊 BENCHMARK 2: VIDORE V3 FINANCE (EN) EVALUATION RESULTS")
    print("=" * 80)
    print(f"| Metric | Run A (Unquantized Baseline) | Run B (Asymmetric Binary Quantized) | Difference |")
    print(f"| :--- | :--- | :--- | :--- |")
    print(f"| **NDCG@5 (Graded)** | {results_run_a['ndcg_at_5']:.4f} | {results_run_b['ndcg_at_5']:.4f} | {ndcg_delta:+.4f} |")
    print(f"| **Recall@1** | {results_run_a['recall_at_1']:.4f} | {results_run_b['recall_at_1']:.4f} | {recall1_delta:+.4f} |")
    print(f"| **Recall@3** | {results_run_a['recall_at_3']:.4f} | {results_run_b['recall_at_3']:.4f} | {recall3_delta:+.4f} |")
    print(f"| **Recall@5 (Single Page)** | {results_run_a['recall_at_5']:.4f} | {results_run_b['recall_at_5']:.4f} | {(results_run_a['recall_at_5'] - results_run_b['recall_at_5']):+.4f} |")
    print(f"| **Recall@5 (Neighbor [N-1, N, N+1])** | {results_run_a['recall_at_5_expanded']:.4f} | {results_run_b['recall_at_5_expanded']:.4f} | {(results_run_a['recall_at_5_expanded'] - results_run_b['recall_at_5_expanded']):+.4f} |")
    print(f"| **MRR@5** | {results_run_a['mrr_at_5']:.4f} | {results_run_b['mrr_at_5']:.4f} | {(results_run_a['mrr_at_5'] - results_run_b['mrr_at_5']):+.4f} |")
    print(f"| **P50 Latency** | {results_run_a['p50_latency_ms']:.1f} ms | {results_run_b['p50_latency_ms']:.1f} ms | {(results_run_b['p50_latency_ms'] - results_run_a['p50_latency_ms']):+.1f} ms |")
    print(f"| **P95 Latency** | {results_run_a['p95_latency_ms']:.1f} ms | {results_run_b['p95_latency_ms']:.1f} ms | {(results_run_b['p95_latency_ms'] - results_run_a['p95_latency_ms']):+.1f} ms |")
    print(f"| **Index RAM** | {results_run_a['estimated_index_ram_mb']:.2f} MB | {results_run_b['estimated_index_ram_mb']:.2f} MB | **~{compression_ratio}x Reduction** |")
    print("=" * 80)
    print(f"📌 Neighbor-Page Expansion Boost: +{expansion_boost_a*100:.1f}% (Run A) / +{expansion_boost_b*100:.1f}% (Run B)")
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
