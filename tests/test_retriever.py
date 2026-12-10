"""Unit tests for Neighbor-Page Expansion in VisualRetriever."""

from unittest.mock import MagicMock, patch
from PIL import Image
import pytest
from src.retriever import VisualRetriever


@pytest.fixture
def mock_retriever_deps():
    """Mocks vector store search, encoder, and storage service."""
    dummy_img = Image.new("RGB", (100, 100), color="white")
    
    with patch("src.retriever.encoder.encode_query") as mock_encode, \
         patch("src.retriever.vector_store.search") as mock_search, \
         patch("src.retriever.storage_service.get_page_bytes", return_value=b"fake_bytes"), \
         patch("src.retriever.Image.open", return_value=dummy_img):
        
        mock_encode.return_value = [[0.1] * 128]
        yield mock_search


def test_neighbor_expansion_first_page_boundary(mock_retriever_deps):
    """Page 1 hit must expand to [1, 2], strictly excluding Page 0."""
    mock_retriever_deps.return_value = [
        {"doc_id": "doc1", "doc_name": "report.pdf", "page_num": 1, "total_pages": 10, "score": 20.0, "image_url": ""}
    ]
    retriever = VisualRetriever(top_k=1, max_expanded_pages=4)
    results = retriever.retrieve("test query")

    page_nums = [r["page_num"] for r in results]
    assert 0 not in page_nums, "Page 0 must never be included"
    assert page_nums == [1, 2]
    assert results[0]["is_matched"] is True
    assert results[1]["is_matched"] is False


def test_neighbor_expansion_last_page_boundary(mock_retriever_deps):
    """Last page hit (e.g. 10 of 10) must expand to [9, 10], strictly excluding Page 11."""
    mock_retriever_deps.return_value = [
        {"doc_id": "doc1", "doc_name": "report.pdf", "page_num": 10, "total_pages": 10, "score": 18.5, "image_url": ""}
    ]
    retriever = VisualRetriever(top_k=1, max_expanded_pages=4)
    results = retriever.retrieve("test query")

    page_nums = [r["page_num"] for r in results]
    assert 11 not in page_nums, "Page 11 must not exceed total_pages=10"
    assert page_nums == [9, 10]


def test_neighbor_expansion_middle_page(mock_retriever_deps):
    """Middle page (e.g. 5 of 10) expands to [4, 5, 6]."""
    mock_retriever_deps.return_value = [
        {"doc_id": "doc1", "doc_name": "report.pdf", "page_num": 5, "total_pages": 10, "score": 19.0, "image_url": ""}
    ]
    retriever = VisualRetriever(top_k=1, max_expanded_pages=4)
    results = retriever.retrieve("test query")

    page_nums = [r["page_num"] for r in results]
    assert page_nums == [4, 5, 6]


def test_neighbor_expansion_max_page_cap(mock_retriever_deps):
    """Multiple distant hits must respect max_expanded_pages=4 limit."""
    mock_retriever_deps.return_value = [
        {"doc_id": "doc1", "doc_name": "report.pdf", "page_num": 2, "total_pages": 20, "score": 22.0, "image_url": ""},
        {"doc_id": "doc1", "doc_name": "report.pdf", "page_num": 15, "total_pages": 20, "score": 21.0, "image_url": ""},
    ]
    retriever = VisualRetriever(top_k=2, max_expanded_pages=4)
    results = retriever.retrieve("test query")

    page_nums = [r["page_num"] for r in results]
    assert len(page_nums) <= 4, f"Expanded pages {page_nums} exceeded cap of 4"
    assert 2 in page_nums
    assert 15 in page_nums


def test_cross_document_diversity_for_comparisons(mock_retriever_deps):
    """When doc_id is None, top hits from different documents are both represented."""
    mock_retriever_deps.return_value = [
        {"doc_id": "samsung", "doc_name": "Samsung_Q3.pdf", "page_num": 5, "total_pages": 16, "score": 25.0, "image_url": ""},
        {"doc_id": "samsung", "doc_name": "Samsung_Q3.pdf", "page_num": 6, "total_pages": 16, "score": 24.5, "image_url": ""},
        {"doc_id": "tesla", "doc_name": "TSLA_Q3.pdf", "page_num": 4, "total_pages": 33, "score": 23.0, "image_url": ""},
    ]
    retriever = VisualRetriever(top_k=2, max_expanded_pages=4)
    results = retriever.retrieve("compare tesla vs samsung q3", doc_id=None)

    doc_ids = {r["doc_id"] for r in results}
    assert doc_ids == {"samsung", "tesla"}
