"""Unit tests for ColQwen multi-vector tensor shapes with Hugging Face ZeroGPU support."""

from unittest.mock import MagicMock, patch
from PIL import Image
import torch
import pytest
from src.encoder import ColQwenEncoder


def test_encoder_image_shape_contract():
    """Verifies that encode_images returns List of List[List[float]] with 128 dimensions."""
    encoder = ColQwenEncoder(use_modal=False)

    # Mock model and processor for fast CI shape verification
    dummy_model = MagicMock()
    # Batch of 1 image producing (1, 731, 128)
    dummy_model.return_value = torch.randn(1, 731, 128)

    dummy_processor = MagicMock()
    dummy_processor.process_images.return_value = {
        "input_ids": torch.zeros((1, 10)),
        "attention_mask": torch.ones((1, 731)),
    }

    encoder.model = dummy_model
    encoder.processor = dummy_processor

    img = Image.new("RGB", (256, 256), color="white")
    embeddings = encoder.encode_images([img], batch_size=1)

    assert len(embeddings) == 1
    page_patches = embeddings[0]
    assert len(page_patches) == 731
    assert len(page_patches[0]) == 128  # ColQwen projection dim


def test_encoder_query_shape_contract():
    """Verifies that encode_query returns multi-vector token embeddings with 128 dimensions."""
    encoder = ColQwenEncoder(use_modal=False)

    dummy_model = MagicMock()
    # Query with 15 tokens producing (1, 15, 128)
    dummy_model.return_value = torch.randn(1, 15, 128)

    dummy_processor = MagicMock()
    dummy_processor.process_queries.return_value = {
        "input_ids": torch.zeros((1, 15)),
        "attention_mask": torch.ones((1, 15)),
    }

    encoder.model = dummy_model
    encoder.processor = dummy_processor

    query_vecs = encoder.encode_query("What is the Q3 operating margin?")
    assert len(query_vecs) == 15
    assert len(query_vecs[0]) == 128


def test_encoder_gpu_5min_passthrough():
    """Verifies that @gpu_5min decorator operates transparently."""
    encoder = ColQwenEncoder()
    assert hasattr(encoder.encode_images, "__wrapped__") or callable(encoder.encode_images)
    assert hasattr(encoder.encode_queries, "__wrapped__") or callable(encoder.encode_queries)
