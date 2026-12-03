import uuid
from typing import List, Optional
from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Citation identifying the exact source chunk used to ground the answer."""
    chunk_id: uuid.UUID
    doc_id: uuid.UUID
    department_id: uuid.UUID
    filename: str
    page_number: int
    section_path: Optional[str] = None
    snippet: str
    rerank_score: float = 0.0
    modality: str = "text"
    asset_uri: Optional[str] = None


# ==========================================
# Hybrid Retrieval Search Schemas
# ==========================================

class SearchRequest(BaseModel):
    """Request payload for hybrid retrieval search."""
    query: str = Field(..., min_length=2, description="Search query or question")
    department_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Optional filter for a specific department. Must belong to user."
    )
    top_k: int = Field(default=5, ge=1, le=20)


class SearchResponse(BaseModel):
    """Response containing retrieved, RRF-fused, and reranked chunks."""
    query: str
    total_results: int
    results: List[Citation]


# ==========================================
# Grounded Generation & Chat Schemas
# ==========================================

class ChatQueryRequest(BaseModel):
    """Request payload for grounded generation with citations."""
    query: str = Field(..., min_length=2, description="User question to be answered from documents")
    department_id: Optional[uuid.UUID] = Field(
        default=None,
        description="Optional filter to scope retrieval to a specific department"
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Number of context chunks to ground on")


class ChatQueryResponse(BaseModel):
    """Response containing grounded answer and source citations."""
    query: str
    answer: str
    citations: List[Citation]
    is_grounded: bool
    context_chunks_used: int
