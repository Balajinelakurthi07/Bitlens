"""Unit tests for PDF Processor module."""

import io
from PIL import Image
import pypdfium2 as pdfium
import pytest
from src.pdf_processor import PDFProcessor


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    """Creates a minimal in-memory 2-page PDF using pypdfium2."""
    doc = pdfium.PdfDocument.new()
    # Create page 1 (standard letter size: 612 x 792 pt)
    page1 = doc.new_page(612, 792)
    # Create page 2 (large size: 1200 x 1600 pt)
    page2 = doc.new_page(1200, 1600)
    
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_rasterize_pdf_structure(sample_pdf_bytes):
    processor = PDFProcessor(max_edge=1280, scale=2.0, jpeg_quality=85)
    pages = processor.rasterize_pdf(sample_pdf_bytes, doc_id="test_doc_123")

    assert len(pages) == 2
    assert pages[0]["doc_id"] == "test_doc_123"
    assert pages[0]["page_num"] == 1
    assert pages[1]["page_num"] == 2
    assert isinstance(pages[0]["image"], Image.Image)
    assert isinstance(pages[0]["bytes"], bytes)


def test_max_edge_capped_at_1280(sample_pdf_bytes):
    processor = PDFProcessor(max_edge=1280, scale=2.0, jpeg_quality=85)
    pages = processor.rasterize_pdf(sample_pdf_bytes, doc_id="test_cap")

    for p in pages:
        w, h = p["image"].size
        assert max(w, h) <= 1280, f"Page dimension {w}x{h} exceeds 1280px limit"


def test_jpeg_compression_and_magic_bytes(sample_pdf_bytes):
    processor = PDFProcessor(max_edge=1280, scale=2.0, jpeg_quality=85)
    pages = processor.rasterize_pdf(sample_pdf_bytes)

    for p in pages:
        # Check JPEG magic header \xff\xd8\xff
        assert p["bytes"].startswith(b"\xff\xd8\xff"), "Output bytes must be valid JPEG"
        # Each page should easily be under 250KB
        assert len(p["bytes"]) < 250 * 1024, f"JPEG size {len(p['bytes'])} exceeds 250KB limit"
