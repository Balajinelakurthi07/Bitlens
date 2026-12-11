"""End-to-End VLM-as-a-Judge Evaluation Runner (FinanceBench or Live Qdrant Corpus)."""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generator import generator
from src.judge import judge

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_llm_judge")


def run_financebench_judge(limit: int = 10) -> Dict[str, Any]:
    from datasets import load_dataset
    from benchmarks.eval_financebench import render_evidence_page_image

    logger.info(f"Loading PatronusAI/financebench (limit={limit})...")
    ds = load_dataset("PatronusAI/financebench", split="train")

    samples: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds):
        if idx >= limit:
            break
        evidences = row.get("evidence") or []
        if not evidences:
            continue

        retrieved_pages: List[Dict[str, Any]] = []
        for ev in evidences[:4]:
            ev_text = ev.get("evidence_text") or ""
            ev_page = ev.get("evidence_page_num") or 1
            doc_name = row.get("doc_name") or "10-K"
            img = render_evidence_page_image(ev_text, doc_name, ev_page)
            retrieved_pages.append(
                {
                    "doc_id": f"fb_{idx}",
                    "doc_name": doc_name,
                    "page_num": int(ev_page) if str(ev_page).isdigit() else 1,
                    "image": img,
                }
            )

        query = row["question"]
        ref_answer = row.get("answer")
        gen = generator.generate_answer(query=query, retrieved_pages=retrieved_pages)
        samples.append(
            {
                "query": query,
                "answer": gen["answer"],
                "retrieved_pages": retrieved_pages,
                "reference_answer": ref_answer,
            }
        )

    return judge.evaluate_batch(samples)


def run_live_judge(queries: List[str], department_id: str = "finance") -> Dict[str, Any]:
    from src.retriever import retriever

    samples: List[Dict[str, Any]] = []
    for q in queries:
        pages = retriever.retrieve(query=q, top_k=6, allowed_department_ids=[department_id])
        gen = generator.generate_answer(query=q, retrieved_pages=pages)
        samples.append(
            {
                "query": q,
                "answer": gen["answer"],
                "retrieved_pages": pages,
            }
        )
    return judge.evaluate_batch(samples)


def main():
    parser = argparse.ArgumentParser(description="BitLens VLM-as-a-Judge Evaluator")
    parser.add_argument("--mode", choices=["financebench", "live"], default="financebench")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--department", type=str, default="finance")
    parser.add_argument("--queries", nargs="*", default=["What were the Q3 revenues and operating margin?"])
    parser.add_argument("--out", type=str, default="benchmarks/results_judge.json")
    args = parser.parse_args()

    if args.mode == "financebench":
        report = run_financebench_judge(limit=args.limit)
    else:
        report = run_live_judge(queries=args.queries, department_id=args.department)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2))
    logger.info(
        f"Judge Complete | Total: {report['total']} | Pass Rate: {report['pass_rate']:.1%} | "
        f"Faithfulness: {report.get('mean_visual_faithfulness')}/5 | "
        f"Citation Precision: {report.get('mean_citation_precision')}/5"
    )


if __name__ == "__main__":
    main()
