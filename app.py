"""BitLens Financial Engine — Live Gradio Application & Hugging Face ZeroGPU App.

Features:
- Live PDF Ingestion & OCR-Free Multi-Vector Indexing (ColQwen2 + Qdrant Late Interaction MAX_SIM).
- Grounded Financial Chat with Gemini 3.5 Flash & Side-by-Side High-Res Cited Page Viewer.
- Live ViDoRe TAT-DQA Benchmark Execution on Hugging Face 5-Minute ZeroGPU (@spaces.GPU(duration=300)).
"""

import io
import os
import time
from pathlib import Path
from typing import List, Tuple, Optional
import gradio as gr
from PIL import Image

from src.pipeline import pipeline
from src.spaces_gpu import gpu_5min
from src.config import settings

# Sample pre-indexed reports
SAMPLE_PDF_DIR = Path("app/services")
SAMPLE_PDFS = {
    "Tesla 2026 Q3 Report (Sample)": str(SAMPLE_PDF_DIR / "tesla.pdf"),
    "Darden Restaurants (DRI) Report": str(SAMPLE_PDF_DIR / "dri.pdf") if (SAMPLE_PDF_DIR / "dri.pdf").exists() else "dri.pdf",
}


def process_pdf_upload(file_obj, sample_choice: Optional[str] = None):
    """Ingests a PDF file into Qdrant multi-vector store."""
    if file_obj is not None:
        pdf_path = file_obj.name
        doc_name = Path(pdf_path).name
    elif sample_choice and sample_choice in SAMPLE_PDFS and Path(SAMPLE_PDFS[sample_choice]).exists():
        pdf_path = SAMPLE_PDFS[sample_choice]
        doc_name = Path(pdf_path).name
    else:
        return "⚠️ Please upload a PDF or select a valid preloaded report.", None

    try:
        start_time = time.time()
        res = pipeline.index_pdf(pdf_path=pdf_path, doc_name=doc_name)
        elapsed = time.time() - start_time
        msg = f"✅ Ingested '{res['doc_name']}' ({res['total_pages']} pages) into Qdrant in {elapsed:.1f}s!"
        return msg, res["doc_id"]
    except Exception as e:
        return f"❌ Ingestion error: {str(e)}", None


def chat_query(message: str, history: List[Tuple[str, str]], current_doc_id: Optional[str]):
    """Queries the Visual RAG engine and returns answer + cited page images."""
    if not message.strip():
        return history, None

    try:
        res = pipeline.query(query=message, top_k=2, doc_id=current_doc_id)
        answer = res.get("answer", "No answer generated.")
        retrieved_pages = res.get("retrieved_pages", [])

        # Format answer with citations
        history = history or []
        history.append((message, answer))

        # Prepare cited page image gallery
        gallery_images = []
        for p in retrieved_pages:
            if "image" in p and isinstance(p["image"], Image.Image):
                caption = f"Page {p['page_num']} (Score: {p.get('score', 0):.2f})"
                gallery_images.append((p["image"], caption))

        return history, gallery_images
    except Exception as e:
        history = history or []
        history.append((message, f"❌ Retrieval error: {str(e)}"))
        return history, None


@gpu_5min(duration=300)
def run_tatdqa_benchmark(limit: int = 100):
    """Runs ViDoRe TAT-DQA benchmark using the 5-Minute Free ZeroGPU quota."""
    import subprocess
    cmd = [".venv/bin/python", "benchmarks/eval_tatdqa.py", "--limit", str(limit)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.stdout or proc.stderr


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI Construction
# ─────────────────────────────────────────────────────────────────────────────

custom_css = """
#gallery { max-height: 520px; overflow-y: auto; }
.chatbot { min-height: 480px; }
"""

with gr.Blocks(title="BitLens Financial Assistant", css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📊 BitLens: Zero-OCR Visual Document Intelligence")
    gr.Markdown(
        "**OCR-Free Multimodal Late Interaction** (`ColQwen2` + `Qdrant MAX_SIM` + `Gemini`). "
        "Directly reads charts, tables, footnotes, and balance sheets without OCR degradation."
    )

    current_doc_id = gr.State(None)

    with gr.Tabs():
        with gr.Tab("💬 Live Financial Chat & Cited Page Viewer"):
            with gr.Row():
                with gr.Column(scale=4):
                    gr.Markdown("### 1. Ingest Financial Report")
                    file_upload = gr.File(label="Upload PDF Filing (10-K, 10-Q, Earnings)", file_types=[".pdf"])
                    sample_dropdown = gr.Dropdown(
                        label="Or Choose Sample Report",
                        choices=list(SAMPLE_PDFS.keys()),
                        value="Tesla 2026 Q3 Report (Sample)",
                    )
                    ingest_btn = gr.Button("🚀 Ingest & Index Visual Pages", variant="primary")
                    ingest_status = gr.Textbox(label="Ingestion Status", interactive=False)

                with gr.Column(scale=8):
                    gr.Markdown("### 2. Grounded Financial QA")
                    chatbot = gr.Chatbot(label="Conversation", height=420)
                    msg_input = gr.Textbox(
                        placeholder="e.g. What are the cumulative unsupervised robotaxi miles in Austin?",
                        label="Ask a Question",
                    )
                    with gr.Row():
                        submit_btn = gr.Button("Submit Query", variant="primary")
                        clear_btn = gr.Button("Clear Chat")

            gr.Markdown("### 3. Cited Page Visual Evidence")
            cited_gallery = gr.Gallery(
                label="Retrieved Evidence Pages (Fed directly to Gemini VLM)",
                columns=3,
                height=380,
                elem_id="gallery",
            )

            # Wiring events
            ingest_btn.click(
                fn=process_pdf_upload,
                inputs=[file_upload, sample_dropdown],
                outputs=[ingest_status, current_doc_id],
            )
            submit_btn.click(
                fn=chat_query,
                inputs=[msg_input, chatbot, current_doc_id],
                outputs=[chatbot, cited_gallery],
            )
            msg_input.submit(
                fn=chat_query,
                inputs=[msg_input, chatbot, current_doc_id],
                outputs=[chatbot, cited_gallery],
            )
            clear_btn.click(lambda: ([], None), outputs=[chatbot, cited_gallery])

        with gr.Tab("📈 ViDoRe TAT-DQA Benchmark (5-Min Free GPU)"):
            gr.Markdown(
                "### Evaluate on Hugging Face ViDoRe TAT-DQA Financial Benchmark\n"
                "Compares **Run A (Unquantized Baseline)** vs **Run B (Binary Quantization + Rescoring)**."
            )
            with gr.Row():
                bench_limit = gr.Radio([10, 50, 100, 250], label="Sample Size (Pairs)", value=100)
                bench_run_btn = gr.Button("⚡ Execute Benchmark Run", variant="primary")
            
            bench_output = gr.Code(label="Benchmark Terminal Output & Metrics", language="markdown", lines=20)
            bench_run_btn.click(fn=run_tatdqa_benchmark, inputs=[bench_limit], outputs=[bench_output])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
