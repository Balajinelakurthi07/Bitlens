import logging
import uuid
from pathlib import Path
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient, models
from src.config import settings

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Manages Qdrant multi-vector collections with Late Interaction (MAX_SIM) and Binary Quantization."""

    def __init__(
        self,
        collection_name: str = settings.QDRANT_COLLECTION,
        url: Optional[str] = settings.QDRANT_URL,
        api_key: Optional[str] = settings.QDRANT_API_KEY,
        path: Optional[str] = settings.QDRANT_PATH,
    ):
        self.collection_name = collection_name
        self.vector_name = "colqwen"
        self.vector_size = 128

        self.is_remote = bool(url)
        if url:
            logger.info(f"Connecting to Qdrant Cloud at {url}")
            self.client = QdrantClient(url=url, api_key=api_key)
        else:
            local_path = Path(path or "./data/qdrant")
            local_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Using local embedded Qdrant storage at {local_path.resolve()}")
            self.client = QdrantClient(path=str(local_path))

        self.init_collection(recreate=False)

    def init_collection(self, recreate: bool = False):
        """Initializes Qdrant collection with MAX_SIM multi-vector comparator and Binary Quantization."""
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            logger.info(f"Recreating collection '{self.collection_name}'...")
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            logger.info(f"Creating Qdrant collection '{self.collection_name}' with MAX_SIM + Binary Quantization...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    self.vector_name: models.VectorParams(
                        size=self.vector_size,
                        distance=models.Distance.COSINE,
                        multivector_config=models.MultiVectorConfig(
                            comparator=models.MultiVectorComparator.MAX_SIM
                        ),
                        hnsw_config=models.HnswConfigDiff(m=0),
                        on_disk=True,
                    )
                },
                quantization_config=models.BinaryQuantization(
                    binary=models.BinaryQuantizationConfig(always_ram=True)
                ),
            )
            logger.info(f"Collection '{self.collection_name}' created successfully!")

        for field_name in ("doc_id", "department_id"):
            try:
                self.client.create_payload_index(
                    collection_name=self.collection_name,
                    field_name=field_name,
                    field_schema=models.PayloadSchemaType.KEYWORD,
                )
            except Exception:
                pass

    def upsert_pages(self, pages_records: List[Dict[str, Any]], batch_size: int = 8):
        """
        Upserts page records into Qdrant in bounded batches to stay well below
        Qdrant Cloud's 32 MB JSON payload limit.
        Each record should contain:
            - doc_id: str
            - doc_name: str
            - page_num: int
            - total_pages: int
            - multivector: List[List[float]] (shape: [num_patches, 128])
            - image_url: str
        """
        points: List[models.PointStruct] = []
        for p in pages_records:
            # Deterministic point ID from doc_id and page_num
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{p['doc_id']}_page_{p['page_num']}"))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={self.vector_name: p["multivector"]},
                    payload={
                        "doc_id": p["doc_id"],
                        "doc_name": p.get("doc_name", "document.pdf"),
                        "department_id": p.get("department_id"),
                        "page_num": p["page_num"],
                        "total_pages": p["total_pages"],
                        "image_url": p.get("image_url", ""),
                    },
                )
            )

        if points:
            for i in range(0, len(points), batch_size):
                batch = points[i : i + batch_size]
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=batch,
                    wait=True,
                )
            logger.info(
                f"Upserted {len(points)} page points into collection '{self.collection_name}' "
                f"(batch_size={batch_size})"
            )

    def search(
        self,
        query_multivector: List[List[float]],
        limit: int = 10,
        doc_id: Optional[str] = None,
        department_id: Optional[str] = None,
        allowed_department_ids: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes Late Interaction (MAX_SIM) search over page multi-vectors.
        Enforces Zero-Trust department multi-tenancy filters when provided.
        """
        must_conditions = []
        if doc_id:
            must_conditions.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
        if department_id:
            must_conditions.append(models.FieldCondition(key="department_id", match=models.MatchValue(value=str(department_id))))
        elif allowed_department_ids:
            str_depts = [str(d) for d in allowed_department_ids]
            must_conditions.append(models.FieldCondition(key="department_id", match=models.MatchAny(any=str_depts)))

        query_filter = models.Filter(must=must_conditions) if must_conditions else None

        search_params = None
        if self.is_remote:
            search_params = models.SearchParams(
                quantization=models.QuantizationSearchParams(
                    rescore=True,
                    oversampling=8.0,
                )
            )

        results = self.client.query_points(
            collection_name=self.collection_name,
            using=self.vector_name,
            query=query_multivector,
            limit=limit,
            query_filter=query_filter,
            search_params=search_params,
        )

        hits: List[Dict[str, Any]] = []
        for point in results.points:
            payload = point.payload or {}
            hits.append(
                {
                    "point_id": point.id,
                    "score": float(point.score),
                    "doc_id": payload.get("doc_id"),
                    "doc_name": payload.get("doc_name"),
                    "department_id": payload.get("department_id"),
                    "page_num": payload.get("page_num"),
                    "total_pages": payload.get("total_pages"),
                    "image_url": payload.get("image_url"),
                }
            )

        return hits

    def list_documents(self, allowed_department_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Lists unique indexed documents filtered by allowed_department_ids."""
        scroll_filter = None
        if allowed_department_ids is not None:
            str_depts = [str(d) for d in allowed_department_ids]
            scroll_filter = models.Filter(
                must=[models.FieldCondition(key="department_id", match=models.MatchAny(any=str_depts))]
            )

        docs: Dict[str, Dict[str, Any]] = {}
        offset = None
        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in points:
                payload = pt.payload or {}
                doc_id = payload.get("doc_id")
                if doc_id and doc_id not in docs:
                    docs[doc_id] = {
                        "doc_id": doc_id,
                        "doc_name": payload.get("doc_name", "document.pdf"),
                        "department_id": payload.get("department_id") or "finance",
                        "total_pages": payload.get("total_pages") or 0,
                    }
            if next_offset is None:
                break
            offset = next_offset

        return sorted(docs.values(), key=lambda d: (d["doc_name"] or "").lower())


vector_store = QdrantVectorStore()
