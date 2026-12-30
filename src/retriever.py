import io
from src.telemetry import span
from src import runtime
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
        catalog: Optional[dict] = None,
    ) -> List[Dict[str, Any]]:
        """
        Encodes query into multi-vector, searches Qdrant, expands top pages to [N-1, N, N+1],
        and loads their page images. Enforces department multi-tenancy filters when provided.
        """
        if catalog is not None and (not catalog or (doc_id and doc_id not in catalog)):
            return []
        eligible = list(catalog) if catalog is not None else None
        k = top_k or self.top_k
        store_mode = "Qdrant Cloud" if vector_store.is_remote else "Local Qdrant"
        logger.info(f"Retriever active: using {store_mode} (collection='{vector_store.collection_name}')")

        # 1. Encode text query into multi-vector [num_tokens, 128]
        with span("encoding") as info:
            query_multivector = runtime.embedding(query, encoder, info)

        # 2. Query Qdrant for top-K pages (oversample when searching across all docs for multi-doc diversity)
        search_limit = max(k * 5, 10) if doc_id is None else k
        with span("qdrant.search"):
            raw_hits = vector_store.search(
                query_multivector=query_multivector,
                limit=search_limit, eligible_ids=eligible,
                doc_id=doc_id,
                department_id=department_id,
                allowed_department_ids=allowed_department_ids,
            )

        if not raw_hits:
            logger.warning("No pages retrieved")
            return []

        # Group by doc_id and allocate up to 2 seed pages per document (up to 6 total pages across docs)
        if doc_id is None:
            per_doc_buckets: Dict[str, List[Dict[str, Any]]] = {}
            for h in raw_hits:
                d_id = h.get("doc_id") or ""
                per_doc_buckets.setdefault(d_id, []).append(h)

            if allowed_department_ids is not None and k >= 2:
                try:
                    auth_docs = list(catalog.values()) if catalog is not None else vector_store.list_documents(allowed_department_ids=allowed_department_ids)
                    if len(auth_docs) > 1:
                        for doc_meta in auth_docs[:6]:
                            d_id = doc_meta.get("doc_id")
                            if d_id and len(per_doc_buckets.get(d_id, [])) < 2:
                                doc_hits = vector_store.search(
                                    query_multivector=query_multivector,
                                    limit=2, eligible_ids=eligible,
                                    doc_id=d_id,
                                    department_id=department_id,
                                    allowed_department_ids=allowed_department_ids,
                                )
                                if doc_hits:
                                    per_doc_buckets[d_id] = doc_hits
                except Exception as exc:
                    logger.debug(f"Cross-document diversity probe skipped: {exc}")

            is_multi_doc = len(per_doc_buckets) > 1
            page_cap = max(self.max_expanded_pages, 6) if is_multi_doc else self.max_expanded_pages
            per_doc_seed_cap = 2 if is_multi_doc else page_cap

            hits: List[Dict[str, Any]] = []
            doc_lists = [bucket[:per_doc_seed_cap] for bucket in per_doc_buckets.values()]
            idx = 0
            while len(hits) < page_cap:
                added = False
                for bucket in doc_lists:
                    if idx < len(bucket) and len(hits) < page_cap:
                        hits.append(bucket[idx])
                        added = True
                if not added:
                    break
                idx += 1
        else:
            page_cap = self.max_expanded_pages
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
                if len(selected_pages) >= page_cap:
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
                if catalog is not None:
                    p.update(catalog[p["doc_id"]])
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
