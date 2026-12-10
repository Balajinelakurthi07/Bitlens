import io
import logging
from typing import List, Dict, Any, Optional
from PIL import Image
from src.encoder import encoder
from src.vector_store import vector_store
from src.storage import storage_service

logger = logging.getLogger(__name__)


class VisualRetriever:
    """Retriever with Late Interaction (ColQwen2.5) and Multi-Page Table Neighbor Expansion."""

    def __init__(self, top_k: int = 2, max_expanded_pages: int = 4):
        self.top_k = top_k
        self.max_expanded_pages = max_expanded_pages

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        doc_id: Optional[str] = None,
        department_id: Optional[str] = None,
        allowed_department_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Encodes query into multi-vector, searches Qdrant, expands top pages to [N-1, N, N+1],
        and loads their page images. Enforces department multi-tenancy filters when provided.
        """
        k = top_k or self.top_k
        store_mode = "Qdrant Cloud" if vector_store.is_remote else "Local Qdrant"
        logger.info(f"Retriever active: using {store_mode} (collection='{vector_store.collection_name}')")

        # 1. Encode text query into multi-vector [num_tokens, 128]
        query_multivector = encoder.encode_query(query)

        # 2. Query Qdrant for top-K pages (oversample when searching across all docs for multi-doc diversity)
        search_limit = max(k * 5, 10) if doc_id is None else k
        raw_hits = vector_store.search(
            query_multivector=query_multivector,
            limit=search_limit,
            doc_id=doc_id,
            department_id=department_id,
            allowed_department_ids=allowed_department_ids,
        )

        if not raw_hits:
            logger.warning(f"No pages retrieved for query: '{query}'")
            return []

        # Diversify seed hits across documents when doc_id is not pinned (enables cross-company comparisons)
        if doc_id is None:
            hits: List[Dict[str, Any]] = []
            seen_docs = set()
            remaining: List[Dict[str, Any]] = []
            for h in raw_hits:
                d_id = h.get("doc_id")
                if d_id not in seen_docs:
                    seen_docs.add(d_id)
                    hits.append(h)
                else:
                    remaining.append(h)

            # If global top-N only matched one document, probe other authorized docs with the same query_multivector
            if allowed_department_ids is not None and len(seen_docs) < k:
                try:
                    auth_docs = vector_store.list_documents(allowed_department_ids=allowed_department_ids)
                    for doc_meta in auth_docs:
                        other_id = doc_meta.get("doc_id")
                        if other_id and other_id not in seen_docs:
                            other_hits = vector_store.search(
                                query_multivector=query_multivector,
                                limit=1,
                                doc_id=other_id,
                                department_id=department_id,
                                allowed_department_ids=allowed_department_ids,
                            )
                            if other_hits:
                                seen_docs.add(other_id)
                                hits.append(other_hits[0])
                        if len(seen_docs) >= self.max_expanded_pages:
                            break
                except Exception as exc:
                    logger.debug(f"Cross-document diversity probe skipped: {exc}")

            target_seeds = max(k, min(len(seen_docs), self.max_expanded_pages))
            for h in remaining:
                if len(hits) >= target_seeds:
                    break
                hits.append(h)
            hits = hits[: self.max_expanded_pages]
        else:
            hits = raw_hits[:k]

        # 3. Neighbor-Page Expansion [N-1, N, N+1]
        # Keep track of pages using composite key (doc_id, page_num)
        selected_pages: Dict[tuple[str, int], Dict[str, Any]] = {}

        # First pass: add direct hits in rank order
        for h in hits:
            p_num = h["page_num"]
            total_p = h.get("total_pages") or 9999
            doc_identifier = h["doc_id"]
            key = (doc_identifier, p_num)

            if key not in selected_pages:
                selected_pages[key] = {
                    "doc_id": doc_identifier,
                    "doc_name": h.get("doc_name"),
                    "department_id": h.get("department_id"),
                    "page_num": p_num,
                    "total_pages": total_p,
                    "score": h["score"],
                    "is_matched": True,
                    "image_url": h.get("image_url", ""),
                }

        # Second pass: expand neighbors prioritizing (p_num + 1, p_num - 1) for forward-spilling tables
        for h in hits:
            p_num = h["page_num"]
            total_p = h.get("total_pages") or 9999
            doc_identifier = h["doc_id"]
            dept_id = h.get("department_id")

            for neighbor in (p_num + 1, p_num - 1):
                if len(selected_pages) >= self.max_expanded_pages:
                    break
                n_key = (doc_identifier, neighbor)
                if 1 <= neighbor <= total_p and n_key not in selected_pages:
                    selected_pages[n_key] = {
                        "doc_id": doc_identifier,
                        "doc_name": h.get("doc_name"),
                        "department_id": dept_id,
                        "page_num": neighbor,
                        "total_pages": total_p,
                        "score": 0.0,
                        "is_matched": False,
                        "image_url": "",
                    }

        # Sort pages in reading order by (doc_id, page_num) for coherent synthesis
        sorted_pages = sorted(selected_pages.values(), key=lambda x: (x["doc_id"], x["page_num"]))

        # 4. Load page images from storage
        retrieved_results: List[Dict[str, Any]] = []
        for p in sorted_pages:
            try:
                img_bytes = storage_service.get_page_bytes(
                    doc_id=p["doc_id"],
                    page_num=p["page_num"],
                    image_url=p.get("image_url"),
                )
                pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                p["image"] = pil_img
                retrieved_results.append(p)
            except Exception as e:
                logger.warning(f"Failed to load image for page {p['page_num']}: {e}")

        return retrieved_results


retriever = VisualRetriever()
