"""Replay frozen visual evidence by default. --fresh calls Modal and Gemini."""
import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path
from unittest.mock import patch

from benchmarks.golden.fixtures import CASES, ROOT, pages


def score(case, expected, ranked, context, answer):
    ids = [int(i) for i in re.findall(r"\[S(\d+)\]", answer)]
    cited = [context[i-1] if 1 <= i <= len(context) else None for i in ids]
    rank = ranked.index(expected)+1 if expected in ranked[:5] else None
    clean = re.sub(r"\[S\d+\]", "", answer).replace(",", "")
    numbers = re.findall(r"(?<![\d.])[-+]?\d+(?:\.\d+)?", clean)
    return {"recall@5": int(bool(rank)), "ndcg@5": 1/math.log2(rank+1) if rank else 0,
            "expected_number": int(any(float(n) == float(case["value"]) for n in numbers)),
            "citation_target": int(bool(cited) and all(page == expected for page in cited))}


def compare(results, baseline):
    if not results or len(results) != len(baseline):
        raise ValueError("Missing cases or incompatible baseline")
    return [f"page {i}: {k} ({actual.get(k)} < {minimum})"
            for i, (actual, reference) in enumerate(zip(results, baseline), 1)
            for k, minimum in reference.items() if actual.get(k, -1) < minimum - 1e-8]


def run(folder, fresh=False, capture=False):
    import numpy as np
    from src.config import RELEASE, settings
    from src.pipeline import fingerprint, describe
    from src.encoder import encoder
    from src.generator import generator
    from src.retriever import retriever
    from src.vector_store import vector_store
    from src.storage import storage_service

    identity = describe(RELEASE, settings, top_k=5, stream=True, compare=False, audit=False)
    cases_hash = fingerprint(CASES)
    vector_path = ROOT / "vectors.npz"
    baseline_path = ROOT / "baseline.json"
    base = {} if capture else json.loads(baseline_path.read_text())
    images = pages()
    if not capture and cases_hash != base["cases_hash"]:
        raise ValueError("Cases changed. Review and recapture the baseline.")
    if fresh:
        remote = encoder._get_remote_encoder()
        p = remote.encode_images.remote(encoder._pil_to_jpeg_bytes(images), batch_size=3)
        q = remote.encode_queries.remote([c["question"] for c in CASES])
        vectors = {f"{k}{i}": np.asarray(v, dtype=np.float16)
                   for k, group in (("p", p), ("q", q)) for i, v in enumerate(group)}
    else:
        vectors = np.load(vector_path, allow_pickle=False)
        if not capture and hashlib.sha256(vector_path.read_bytes()).hexdigest() != base["vector_hash"]:
            raise ValueError("Recorded vectors changed without a new baseline")
    if capture and fresh:
        vector_path = Path(folder)/"vectors.npz"
        np.savez_compressed(vector_path, **vectors)
    for i, page in enumerate(images):
        path = storage_service.local_dir / "report" / f"page_{i+1}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        page.save(path, quality=95)
        vector_store.upsert_pages([dict(doc_id="report", doc_name="North Quay.pdf",
            department_id="finance", page_num=i+1, total_pages=len(images),
            multivector=vectors[f"p{i}"].astype(float).tolist())])
    catalog = {"report": {"doc_id": "report", "doc_name": "North Quay.pdf"}}
    results, records, failures = [], [], []
    for i, case in enumerate(CASES):
        vector = vectors[f"q{i}"].astype(float).tolist()
        with patch.object(encoder, "encode_query", return_value=vector):
            evidence = retriever.retrieve(case["question"], top_k=5, doc_id="report",
                                          allowed_department_ids=["finance"], catalog=catalog)
        context = [p["page_num"] for p in evidence]
        ranked = [p["page_num"] for p in sorted(evidence, key=lambda p: -p["score"]) if p["is_matched"]]
        metrics = {}
        if fresh or capture:
            answer = "".join(generator.stream_answer(case["question"], evidence, metrics=metrics))
            records.append(dict(answer=answer, context=context, model=metrics.get("model"),
                                provider_version=metrics.get("provider_version")))
        else:
            record = base["records"][i]
            if context != record["context"]:
                failures.append(f"Page {i+1}: changed evidence order. Fresh evaluation required.")
            answer = record["answer"]
        results.append(score(case, i+1, ranked, context, answer))
    vector_store.client.close()
    if capture:
        candidate = dict(cases_hash=cases_hash, vector_hash=hashlib.sha256(vector_path.read_bytes()).hexdigest(),
                         pipeline=identity, records=records, scores=results)
        Path("baseline.candidate.json").write_text(json.dumps(candidate, indent=2)+"\n")
        if fresh:
            Path("vectors.candidate.npz").write_bytes(vector_path.read_bytes())
    else:
        failures += compare(results, base["scores"])
        if not fresh and base["pipeline"]["pipeline_id"] != identity["pipeline_id"]:
            failures.append("Pipeline changed. Review a fresh baseline before merging.")
    averages = {metric: round(sum(r[metric] for r in results)/len(results), 5) for metric in results[0]}
    report = dict(mode="fresh" if fresh or capture else "replay", pipeline=identity,
                  cases=len(results), scores=results, averages=averages, failures=failures)
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="Use current Modal and Gemini models")
    parser.add_argument("--capture", action="store_true", help="Write candidate files for review")
    args = parser.parse_args()
    if args.capture and not args.fresh:
        parser.error("Use --fresh --capture to refresh both vectors and answers")
    with tempfile.TemporaryDirectory() as folder:
        for name in ("QDRANT_URL", "QDRANT_API_KEY", "DATABASE_URL", "REGISTRY_DATABASE_URL",
                     "REDIS_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "INGEST_QUEUE",
                     "AWS_ACCESS_KEY_ID", "S3_ENDPOINT_URL", "R2_ENDPOINT_URL", "R2_ACCESS_KEY_ID"):
            os.environ[name] = ""
        if not args.fresh and not args.capture:
            os.environ.update(GEMINI_API_KEY="", GEMINI_API="")
        os.environ.update(QDRANT_PATH=folder+"/q", LOCAL_STORAGE_DIR=folder+"/pages",
                          QDRANT_COLLECTION="golden", LANGSMITH_TRACING="false")
        run(folder, args.fresh, args.capture)


if __name__ == "__main__":
    main()
