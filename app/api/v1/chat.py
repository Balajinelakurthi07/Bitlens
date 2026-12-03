import uuid
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import get_db
from app.core.security import get_current_user_context, AuthenticatedUserContext
from app.schemas.chat import (
    SearchRequest,
    SearchResponse,
    ChatQueryRequest,
    ChatQueryResponse,
    Citation,
)
from src.retriever import retriever as visual_retriever
from src.generator import generator as visual_generator

router = APIRouter(prefix="/chat", tags=["Retrieval & Chat"])


@router.post("/search", response_model=SearchResponse)
async def visual_search_pages(
    request: SearchRequest,
    auth_ctx: AuthenticatedUserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
):
    """
    Executes Zero-Trust Late Interaction Search (ColQwen2 + Qdrant MAX_SIM).
    Guarantees results NEVER leak outside user's authorized departments.
    """
    if request.department_id and request.department_id not in auth_ctx.department_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access Denied: You are not authorized to search within this department."
        )

    allowed_depts = [str(d) for d in auth_ctx.department_ids]
    filter_dept = str(request.department_id) if request.department_id else None

    visual_pages = visual_retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        department_id=filter_dept,
        allowed_department_ids=allowed_depts,
    )

    citations = []
    for p in visual_pages:
        d_id = p["doc_id"]
        doc_uuid = uuid.UUID(d_id) if len(d_id) == 36 else uuid.uuid5(uuid.NAMESPACE_DNS, d_id)
        dept_val = p.get("department_id")
        dept_uuid = uuid.UUID(dept_val) if (dept_val and len(dept_val) == 36) else (request.department_id or auth_ctx.department_ids[0])
        citations.append(
            Citation(
                chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"{d_id}_p{p['page_num']}"),
                doc_id=doc_uuid,
                department_id=dept_uuid,
                filename=p.get("doc_name") or "document.pdf",
                page_number=p["page_num"],
                section_path=f"Visual Page {p['page_num']}",
                snippet=f"Retrieved Page {p['page_num']} via ColQwen2 multi-vector similarity (Score: {p['score']:.2f})",
                rerank_score=round(p["score"], 4),
                modality="image",
                asset_uri=p.get("image_url"),
            )
        )

    return SearchResponse(
        query=request.query,
        total_results=len(citations),
        results=citations,
    )


@router.post("/query", response_model=ChatQueryResponse)
async def ask_department_knowledge(
    request: ChatQueryRequest,
    auth_ctx: AuthenticatedUserContext = Depends(get_current_user_context),
    db: AsyncSession = Depends(get_db),
):
    """
    End-to-End Grounded Generation:
    1. Retrieves top pages strictly bounded to user's authorized departments via ColQwen2 + Qdrant MAX_SIM.
    2. Expands adjacent neighbor pages [N-1, N, N+1].
    3. Synthesizes a grounded multimodal answer with inline citations [Page X].
    4. Automatically refuses if evidence is missing.
    """
    if request.department_id and request.department_id not in auth_ctx.department_ids:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access Denied: You are not authorized to query this department."
        )

    allowed_depts = [str(d) for d in auth_ctx.department_ids]
    filter_dept = str(request.department_id) if request.department_id else None

    visual_pages = visual_retriever.retrieve(
        query=request.query,
        top_k=min(request.top_k, 3),
        department_id=filter_dept,
        allowed_department_ids=allowed_depts,
    )

    if visual_pages:
        # Generate visually grounded answer via Gemini
        synthesis = visual_generator.generate_answer(
            query=request.query,
            retrieved_pages=visual_pages,
        )
        answer = synthesis["answer"]
        is_grounded = "not available in the provided document" not in answer.lower()

        citations = []
        if is_grounded:
            for p in visual_pages:
                d_id = p["doc_id"]
                doc_uuid = uuid.UUID(d_id) if len(d_id) == 36 else uuid.uuid5(uuid.NAMESPACE_DNS, d_id)
                dept_val = p.get("department_id")
                dept_uuid = uuid.UUID(dept_val) if (dept_val and len(dept_val) == 36) else (request.department_id or auth_ctx.department_ids[0])
                citations.append(
                    Citation(
                        chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"{d_id}_p{p['page_num']}"),
                        doc_id=doc_uuid,
                        department_id=dept_uuid,
                        filename=p.get("doc_name") or "document.pdf",
                        page_number=p["page_num"],
                        section_path=f"Visual Page {p['page_num']}",
                        snippet=f"Retrieved Page {p['page_num']} via ColQwen2 multi-vector similarity (Score: {p['score']:.2f})",
                        rerank_score=round(p["score"], 4),
                        modality="image",
                        asset_uri=p.get("image_url"),
                    )
                )

        return ChatQueryResponse(
            query=request.query,
            answer=answer,
            citations=citations,
            is_grounded=is_grounded,
            context_chunks_used=len(citations),
        )

    # If no pages found or user has no access to any documents
    return ChatQueryResponse(
        query=request.query,
        answer="The requested information is not available in your accessible documents.",
        citations=[],
        is_grounded=False,
        context_chunks_used=0,
    )
