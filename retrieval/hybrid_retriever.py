"""
retrieval/hybrid_retriever.py

Hybrid retrieval: BM25 + dense vectors -> RRF fusion -> rerank.
"""
from pathlib import Path
import re

from core.models import Chunk, RetrievedChunk
from vectordb.client import get_db_client
from vectordb.schema import CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION
from retrieval.embedder import Embedder
from retrieval.bm25_index import BM25Index
from retrieval.reranker import Reranker
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """
    Main retrieval interface for the pipeline.
    """

    def __init__(self):
        self.cfg = settings.retrieval
        self.db = get_db_client()
        self.embedder = Embedder()
        self.bm25 = BM25Index()
        self.reranker = Reranker()
        self._bm25_loaded = False

    def search(
        self,
        query: str,
        top_k: int = None,
        collections: list[str] = None,
        filters: dict = None,
        skip_rerank: bool = False,
    ) -> list[RetrievedChunk]:
        """
        Full hybrid retrieval pipeline.
        """
        top_k = top_k or self.cfg.top_k_final
        collections = collections or [CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION]

        dense_results = self._dense_search(query, collections, filters)
        bm25_results = self._bm25_search(query, collections, filters)
        fused = self._rrf_fuse(dense_results, bm25_results)

        candidate_limit = max(top_k, self.cfg.top_k_final) * 4
        candidate_ids = [chunk_id for chunk_id, _ in fused[:candidate_limit]]
        retrieved = self._fetch_chunks(candidate_ids, collections)

        score_map = {chunk_id: score for chunk_id, score in fused}
        dense_score_map = {chunk_id: score for chunk_id, score in dense_results}
        bm25_score_map = {chunk_id: score for chunk_id, score in bm25_results}

        retrieved_chunks = []
        for chunk in retrieved:
            retrieved_chunks.append(RetrievedChunk(
                chunk=chunk,
                dense_score=dense_score_map.get(chunk.id, 0.0),
                bm25_score=bm25_score_map.get(chunk.id, 0.0),
                rrf_score=score_map.get(chunk.id, 0.0),
            ))

        retrieved_chunks = self._apply_exact_match_boost(query, retrieved_chunks)

        if not skip_rerank and retrieved_chunks:
            retrieved_chunks = self.reranker.rerank(query, retrieved_chunks)

        retrieved_chunks.sort(key=lambda x: x.final_score, reverse=True)
        return retrieved_chunks[:top_k]

    def _dense_search(
        self,
        query: str,
        collections: list[str],
        filters: dict = None,
    ) -> list[tuple[str, float]]:
        """
        Embed the query and search all specified collections.
        Returns a list of (chunk_id, cosine_similarity_score).
        """
        query_vector = self.embedder.embed(query)
        results = []

        from qdrant_client.models import Filter, FieldCondition, MatchValue

        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
            ]
            qdrant_filter = Filter(must=conditions)

        for collection in collections:
            try:
                hits = self.db.client.search(
                    collection_name=collection,
                    query_vector=query_vector.tolist(),
                    limit=self.cfg.top_k_dense,
                    query_filter=qdrant_filter,
                    with_payload=False,
                )
                for hit in hits:
                    results.append((str(hit.id), hit.score))
            except Exception as e:
                logger.warning(f"Dense search failed for collection {collection}: {e}")

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:self.cfg.top_k_dense]

    def _bm25_search(
        self,
        query: str,
        collections: list[str],
        filters: dict = None,
    ) -> list[tuple[str, float]]:
        """Keyword search via BM25 index."""
        if not self._bm25_loaded:
            self.bm25._ensure_loaded()
            self._bm25_loaded = True
        return self.bm25.search(
            query,
            top_k=self.cfg.top_k_bm25,
            collections=collections,
            filters=filters,
        )

    def _rrf_fuse(
        self,
        dense_results: list[tuple[str, float]],
        bm25_results: list[tuple[str, float]],
    ) -> list[tuple[str, float]]:
        """
        Reciprocal Rank Fusion.
        """
        k = self.cfg.rrf_k
        rrf_scores: dict[str, float] = {}

        for rank, (chunk_id, _) in enumerate(dense_results, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1 / (k + rank)

        for rank, (chunk_id, _) in enumerate(bm25_results, start=1):
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1 / (k + rank)

        return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)

    def _apply_exact_match_boost(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        """Prefer code chunks when the query names a function, class, or file explicitly."""
        query_lower = query.lower()
        normalized_query = self._normalize_identifier(query)
        code_focused = self._is_code_focused_query(query)

        for retrieved in retrieved_chunks:
            chunk = retrieved.chunk
            bonus = 0.0

            if self._identifier_in_query(chunk.function_name, query_lower, normalized_query):
                bonus += 0.020
            if self._identifier_in_query(chunk.class_name, query_lower, normalized_query):
                bonus += 0.020
            if self._identifier_in_query(Path(chunk.source_file).stem, query_lower, normalized_query):
                bonus += 0.010
            if code_focused and str(chunk.chunk_type).startswith("ChunkType.CODE"):
                bonus += 0.004

            if bonus:
                retrieved.rrf_score += bonus

        return retrieved_chunks

    def _identifier_in_query(
        self,
        name: str | None,
        query_lower: str,
        normalized_query: str,
    ) -> bool:
        if not name:
            return False
        if name.lower() in query_lower:
            return True
        normalized_name = self._normalize_identifier(name)
        return bool(normalized_name and normalized_name in normalized_query)

    def _normalize_identifier(self, text: str) -> str:
        with_spaces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        return re.sub(r"[^a-z0-9]+", " ", with_spaces.lower()).strip()

    def _is_code_focused_query(self, query: str) -> bool:
        query_lower = query.lower()
        return any(marker in query_lower for marker in [
            "function",
            "class",
            "method",
            "module",
            "file",
            "def ",
            "import ",
            "::",
            "()",
            "_",
        ])

    def _fetch_chunks(self, chunk_ids: list[str], collections: list[str]) -> list[Chunk]:
        """
        Fetch full chunk payloads from Qdrant by ID.
        """
        chunks = []
        ids_set = set(chunk_ids)

        for collection in collections:
            if not ids_set:
                break

            try:
                records = self.db.client.retrieve(
                    collection_name=collection,
                    ids=list(ids_set),
                    with_payload=True,
                )
                for record in records:
                    chunk = Chunk.from_dict(record.payload)
                    chunk.id = str(record.id)
                    chunks.append(chunk)
                    ids_set.discard(str(record.id))
            except Exception as e:
                logger.debug(f"Fetch from {collection}: {e}")

        return chunks
