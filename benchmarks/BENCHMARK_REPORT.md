# Consolidated VisRAG Benchmark Evaluation Report

Evaluation of **ColQwen2.5 Late Interaction** visual document retrieval across three financial industry benchmarks:
1. **ViDoRe TAT-DQA** (`vidore/tatdqa_test`): Table and arithmetic retrieval on financial reports.
2. **ViDoRe v3 Finance** (`vidore/vidore_v3_finance_en`): SEC 10-K/10-Q multi-page financial corpus.
3. **FinanceBench** (`PatronusAI/financebench`): Real-world SEC 10-K financial queries with evidence pages.

Comparing **Run A (Unquantized FP32 Baseline)** vs. **Run B (Asymmetric 1-bit Quantized + 8.0x Oversampling + Float Rescoring)**.

---

## Summary Metrics Table

| Benchmark | Mode | NDCG@5 (Run A / B) | Recall@1 (Run A / B) | Recall@3 (Run A / B) | RAM Reduction | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **ViDoRe TAT-DQA** | `full` | **0.7928** / **0.7922** | 0.6723 / 0.6723 | 0.8413 / 0.8406 | **32.0x** | ✅ Passed (<2% drop) |
| **ViDoRe v3 Finance (EN)** | `full` | **0.4817** / **0.4813** | 0.4946 / 0.4935 | 0.7152 / 0.7131 | **32.0x** | ✅ Passed (<2% drop) |
| **PatronusAI FinanceBench** | `full` | **0.6131** / **0.6131** | 0.4867 / 0.4867 | 0.6933 / 0.6933 | **31.9x** | ✅ Passed (<2% drop) |

---

## Detailed Benchmark Breakdowns

### ViDoRe TAT-DQA
- **Dataset**: `vidore/tatdqa_test`
- **Evaluated Queries**: 1663 | **Compute**: Modal Serverless GPU (NVIDIA L4)

| Metric | Run A (Unquantized) | Run B (Asymmetric Binary Quantized) | Delta |
| :--- | :--- | :--- | :--- |
| **NDCG@5** | 0.7928 | 0.7922 | +0.0006 |
| **Recall@1** | 0.6723 | 0.6723 | +0.0000 |
| **Recall@3** | 0.8413 | 0.8406 | +0.0007 |
| **MRR@5** | 0.7601 | 0.7597 | +0.0004 |
| **P50 Latency** | 4.4 ms | 5.0 ms | - |
| **Index RAM** | 102.12 MB | 3.19 MB | **32.0x** |

### ViDoRe v3 Finance (EN)
- **Dataset**: `vidore/vidore_v3_finance_en`
- **Evaluated Queries**: 1854 | **Compute**: Modal Serverless GPU (NVIDIA L4)

| Metric | Run A (Unquantized) | Run B (Asymmetric Binary Quantized) | Delta |
| :--- | :--- | :--- | :--- |
| **NDCG@5** | 0.4817 | 0.4813 | +0.0004 |
| **Recall@1** | 0.4946 | 0.4935 | +0.0011 |
| **Recall@3** | 0.7152 | 0.7131 | +0.0021 |
| **MRR@5** | 0.6104 | 0.6088 | +0.0016 |
| **P50 Latency** | 60.2 ms | 60.3 ms | - |
| **Index RAM** | 1084.58 MB | 33.89 MB | **32.0x** |

**Neighbor-Page Expansion [N-1, N, N+1] Boost**: +5.8% Recall@5 boost on multi-page 10-K filings.

### PatronusAI FinanceBench
- **Dataset**: `PatronusAI/financebench`
- **Evaluated Queries**: 150 | **Compute**: Modal Serverless GPU (NVIDIA L4)

| Metric | Run A (Unquantized) | Run B (Asymmetric Binary Quantized) | Delta |
| :--- | :--- | :--- | :--- |
| **NDCG@5** | 0.6131 | 0.6131 | +0.0000 |
| **Recall@1** | 0.4867 | 0.4867 | +0.0000 |
| **Recall@3** | 0.6933 | 0.6933 | +0.0000 |
| **MRR@5** | 0.5957 | 0.5957 | +0.0000 |
| **P50 Latency** | 3.5 ms | 4.3 ms | - |
| **Index RAM** | 61.93 MB | 1.94 MB | **31.9x** |

