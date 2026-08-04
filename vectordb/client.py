"""
vectordb/client.py

Qdrant connection and collection management.
Handles: create, delete, list collections, health check.
"""
from typing import TYPE_CHECKING, Any, Optional, cast
from utils.logger import get_logger
from configs import settings
from vectordb.schema import (
    ALL_COLLECTIONS, VECTOR_CONFIG, PAYLOAD_SCHEMAS, OPTIMIZER_CONFIG
)

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
else:
    QdrantClient = Any

logger = get_logger(__name__)


class VectorDBClient:
    """
    Wrapper around the Qdrant client.
    Manages collection lifecycle.

    Usage:
        db = VectorDBClient()
        db.setup_all_collections()   # Creates all collections if they don't exist
        db.health_check()            # Verify connection
    """

    def __init__(self):
        self._client: "QdrantClient | None" = None

    @property
    def client(self) -> "QdrantClient":
        """Lazy-connect to Qdrant."""
        if self._client is None:
            self._connect()
        client = self._client
        if client is None:
            raise RuntimeError("Qdrant client was not initialized")
        return cast("QdrantClient", client)

    def _connect(self) -> None:
        try:
            from qdrant_client import QdrantClient
            self._client = QdrantClient(
                 path=settings.qdrant.path, 
            )
            logger.info(f"Connected to Qdrant at {settings.qdrant.host}:{settings.qdrant.port}")
        except Exception as e:
            raise ConnectionError(
                f"Cannot connect to Qdrant at {settings.qdrant.host}:{settings.qdrant.port}.\n"
                f"Start Qdrant with: docker run -p 6333:6333 qdrant/qdrant\n"
                f"Error: {e}"
            )

    def health_check(self) -> bool:
        """Return True if Qdrant is reachable."""
        try:
            client = self.client
            info = client.get_collections()
            logger.info(f"Qdrant healthy. Collections: {[c.name for c in info.collections]}")
            return True
        except Exception as e:
            logger.error(f"Qdrant health check failed: {e}")
            return False

    def setup_all_collections(self, recreate: bool = False):
        """
        Create all collections (code_chunks, doc_chunks, sop_chunks, image_chunks).
        If recreate=True, drops and recreates existing collections.
        """
        for collection_name in ALL_COLLECTIONS:
            self._setup_collection(collection_name, recreate=recreate)

    def _setup_collection(self, name: str, recreate: bool = False):
        """Create a single collection with proper schema."""
        client = self.client
        existing = [c.name for c in client.get_collections().collections]

        if name in existing:
            if recreate:
                logger.warning(f"Dropping collection: {name}")
                client.delete_collection(name)
            else:
                logger.info(f"Collection already exists: {name}")
                return

        logger.info(f"Creating collection: {name}")
        client.create_collection(
            collection_name=name,
            vectors_config=VECTOR_CONFIG,
            optimizers_config=OPTIMIZER_CONFIG,
        )

        # Create payload indexes for fast metadata filtering
        payload_schema = PAYLOAD_SCHEMAS.get(name, {})
        for field_name, field_type in payload_schema.items():
            client.create_payload_index(
                collection_name=name,
                field_name=field_name,
                field_schema=field_type,
            )
            logger.debug(f"  Created index: {name}.{field_name}")

        logger.info(f"Collection ready: {name}")

    def get_collection_stats(self, collection_name: str) -> dict:
        """Return count and status of a collection."""
        try:
            client = self.client
            info = client.get_collection(collection_name)
            vectors_count = getattr(info, "vectors_count", None)
            if vectors_count is None:
                vectors_count = getattr(info, "points_count", None)
            if not vectors_count:
                vectors_count = self._count_points(collection_name)
            return {
                "name": collection_name,
                "vectors_count": vectors_count,
                "indexed_vectors_count": getattr(info, "indexed_vectors_count", None),
                "status": str(info.status),
            }
        except Exception as e:
            return {"name": collection_name, "error": str(e)}

    def get_all_stats(self) -> list[dict]:
        """Stats for all collections."""
        return [self.get_collection_stats(name) for name in ALL_COLLECTIONS]

    def _count_points(self, collection_name: str) -> int:
        """
        Fallback count for local Qdrant, where vectors_count may stay unset.
        """
        total = 0
        offset = None
        while True:
            records, offset = self.client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            total += len(records)
            if offset is None:
                break
        return total

    def search(
        self,
        *,
        collection_name: str,
        query_vector: list[float],
        limit: int,
        query_filter=None,
        with_payload: bool = False,
    ):
        """Compatibility wrapper for Qdrant dense search across client versions."""
        client = self.client

        search_method = getattr(client, "search", None)
        if callable(search_method):
            return search_method(
                collection_name=collection_name,
                query_vector=query_vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=with_payload,
                with_vectors=False,
            )

        query_points_method = getattr(client, "query_points", None)
        if callable(query_points_method):
            response = query_points_method(
                collection_name=collection_name,
                query=query_vector,
                limit=limit,
                query_filter=query_filter,
                with_payload=with_payload,
                with_vectors=False,
            )
            points = getattr(response, "points", None)
            if points is not None:
                return list(points)
            if isinstance(response, list):
                return response
            raise TypeError(
                f"Unsupported query_points response type: {type(response).__name__}"
            )

        raise AttributeError(
            "Qdrant client does not expose a supported dense-search method "
            "(expected search or query_points)."
        )

    def delete_by_source_file(self, collection_name: str, source_file: str):
        """
        Delete all chunks from a specific file.
        Used by the git hook when a file is modified or deleted.
        """
        from qdrant_client.models import Filter, FieldCondition, MatchValue

        client = self.client
        client.delete(
            collection_name=collection_name,
            points_selector=Filter(
                must=[FieldCondition(
                    key="source_file",
                    match=MatchValue(value=source_file)
                )]
            ),
        )
        logger.info(f"Deleted chunks for file: {source_file} from {collection_name}")


# Singleton instance
_db_client: Optional[VectorDBClient] = None

def get_db_client() -> VectorDBClient:
    global _db_client
    if _db_client is None:
        _db_client = VectorDBClient()
    return _db_client
