# Phase 2 Plan: Rigorous Testing & Financial Benchmarking (`ViDoRe / TAT-DQA`)

## 1. Executive Summary

Phase 1 established the end-to-end Visually Grounded Financial RAG engine (`pypdfium2` + `ColQwen2` + `Qdrant MAX_SIM` + `Gemini`).

The objective of **Phase 2** is to rigorously validate the system's accuracy, compression efficiency, and latency against public industry benchmarks. Specifically, we will:
1. Build a **unit and integration test suite** to prevent regression across rasterization, tensor encoding, vector indexing, and neighbor-page expansion.
2. Implement an automated **financial evaluation pipeline** using the standard ViDoRe benchmark (**`vidore/tatdqa_test`**), evaluating complex financial tables and arithmetic queries.
3. Quantify the trade-offs of **Binary Quantization** (measuring if accuracy degradation stays under 2% while achieving ~32x vector memory compression).

---

## 2. End-to-End Execution Path

```mermaid
flowchart TD
    subgraph S1["Milestone 2.1: Unit & Pipeline Testing"]
        T1["test_pdf_processor.py<br/>(150 DPI, 1280px cap, JPEG size)"]
        T2["test_encoder.py<br/>(Tensor dims: [N, 128], MPS/BF16)"]
        T3["test_vector_store.py<br/>(MAX_SIM, Payload ACL filter)"]
        T4["test_retriever_expansion.py<br/>([N-1, N, N+1] boundary limits)"]
    end

    subgraph S2["Milestone 2.2: ViDoRe TAT-DQA Benchmarking"]
        D1["Hugging Face Dataset<br/>vidore/tatdqa_test"]
        E1["ColQwen2 Visual Encoding<br/>(Query & Page Patches)"]
        
        subgraph COMP["Comparative Evaluation Protocol"]
            R1["Run A: Unquantized (BF16/FP32 Baseline)<br/>Full precision Late Interaction"]
            R2["Run B: Binary Quantized (1-bit RAM)<br/>Oversampling 2.0x + On-Disk Rescore"]
        end
        
        M1["Metrics Computation Engine<br/>• NDCG@5<br/>• Recall@1 & Recall@3<br/>• MRR@5<br/>• Query Latency (ms)<br/>• Index RAM (MB)"]
    end

    subgraph S3["Milestone 2.3: Results & Verification Gate"]
        OUT1["benchmarks/results.json"]
        OUT2["PHASE_2_SUMMARY.md Report"]
        GATE["Verification Gate:<br/>NDCG@5 drop < 2% & RAM reduced ~32x"]
    end

    S1 --> S2
    D1 --> E1
    E1 --> R1 & R2
    R1 & R2 --> M1
    M1 --> OUT1 & OUT2
    OUT1 --> GATE
```

---

## 3. Milestones Breakdown

### Milestone 2.1: Unit & Pipeline Test Suite (`tests/`)

We will create automated `pytest` suites covering the 4 core pipeline modules:
* **`tests/test_pdf_processor.py`**:
  * Tests that rendered PIL image dimensions have their longest edge capped at `1280px`.
  * Verifies aspect ratio is preserved without distortion.
  * Validates that JPEG compression produces high-fidelity images under `250 KB` per page.
* **`tests/test_encoder.py`**:
  * Verifies `encode_images` outputs 3D tensors of shape `(batch, num_patches, 128)`.
  * Verifies `encode_query` outputs 2D tensors of shape `(num_tokens, 128)`.
  * Verifies Apple Silicon GPU (`mps`) / `bfloat16` precision auto-detection.
* **`tests/test_vector_store.py`**:
  * Tests collection creation with `MAX_SIM` multi-vector configuration.
  * Validates that `department_id` payload filters strictly prevent cross-tenant vector leakage.
  * Verifies idempotency of page upserts.
* **`tests/test_retriever_expansion.py`**:
  * Tests edge boundaries of Neighbor-Page Expansion $[N-1, N, N+1]$:
    * Page 1 retrieved $\rightarrow$ $[1, 2]$ (no Page 0).
    * Last page $P_{max}$ retrieved $\rightarrow$ $[P_{max}-1, P_{max}]$ (no $P_{max}+1$).
    * Deduplication capped at 4 pages maximum.

---

### Milestone 2.2: Financial Benchmarking Engine (`benchmarks/eval_tatdqa.py`)

* **Dataset**: `vidore/tatdqa_test` (from Hugging Face ViDoRe benchmark).
  * Contains real-world financial documents with complex tabular layouts, footnotes, and challenging arithmetic questions.
* **Dual-Run Protocol**:
  1. **Run A (Unquantized Baseline)**:
     * Full-precision multi-vectors stored in memory.
     * Evaluates peak theoretical retrieval accuracy.
  2. **Run B (Binary Quantized + Rescoring)**:
     * Vectors 1-bit quantized in RAM (`always_ram=True`).
     * Search with `oversampling=2.0` and on-disk float rescoring.
* **Evaluated Metrics**:
  * **NDCG@5**: Normalized Discounted Cumulative Gain at Top-5 hits.
  * **Recall@1 & Recall@3**: Frequency with which the gold page appears in Top-1 and Top-3.
  * **MRR@5**: Mean Reciprocal Rank across queries.
  * **P95 Latency**: Search and late-interaction execution latency in milliseconds.
  * **Memory Footprint**: RAM consumed per 1,000 pages (MB).

---

### Milestone 2.3: Verification Gate & Output Artifacts

* Serializes all metrics into `benchmarks/results.json`.
* Renders a comparative markdown table in `PHASE_2_SUMMARY.md`.
* **Pass Criteria**:
  * Unit tests: 100% pass rate.
  * Quantization efficiency: RAM reduction $\ge 25\times$.
  * Accuracy retention: NDCG@5 delta between Run A and Run B $\le 2\%$.
