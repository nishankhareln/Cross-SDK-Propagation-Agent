"""
retrieval/reranker.py

Cross-encoder reranker — the final scoring step before returning results.

Why rerank?
  BM25 + dense retrieval gets good recall (finds relevant chunks).
  But the ranking within the top-20 isn't perfect.
  A cross-encoder sees (query, chunk) together and scores them jointly —
  much more accurate than the two-tower approach used at retrieval time.

Options:
  1. Cohere Rerank API  (best quality, requires API key)
  2. Local cross-encoder (sentence-transformers, no API key needed)
"""
from typing import Optional
from core.models import RetrievedChunk
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """
    Reranks a list of retrieved chunks using a cross-encoder model.

    Usage:
        reranker = Reranker()
        reranked = reranker.rerank("fix login timeout", retrieved_chunks)
    """

    def __init__(self):
        self.cfg = settings.retrieval
        self._cohere_client = None
        self._local_model = None

    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_n: Optional[int] = None,
    ) -> list[RetrievedChunk]:
        """
        Rerank chunks by relevance to query.
        Returns the same list with rerank_score populated, sorted best-first.
        """
        if not chunks:
            return chunks

        top_n = top_n or self.cfg.top_k_final

        if self.cfg.reranker_provider == "cohere":
            return self._rerank_cohere(query, chunks, top_n)
        else:
            return self._rerank_local(query, chunks, top_n)

    def _rerank_cohere(
        self, query: str, chunks: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        """Use Cohere Rerank API."""
        try:
            import cohere, os
            if self._cohere_client is None:
                key = os.getenv("COHERE_API_KEY")
                if not key:
                    logger.warning(
                        "COHERE_API_KEY not set — falling back to local reranker"
                    )
                    return self._rerank_local(query, chunks, top_n)
                self._cohere_client = cohere.Client(key)

            documents = [chunk.chunk.text for chunk in chunks]
            response = self._cohere_client.rerank(
                model=self.cfg.cohere_model,
                query=query,
                documents=documents,
                top_n=top_n,
                return_documents=False,
            )

            # Map scores back to chunks
            for result in response.results:
                chunks[result.index].rerank_score = result.relevance_score

            chunks.sort(key=lambda x: x.rerank_score or 0, reverse=True)
            return chunks[:top_n]

        except Exception as e:
            logger.warning(f"Cohere rerank failed: {e} — using RRF scores")
            return sorted(chunks, key=lambda x: x.rrf_score, reverse=True)[:top_n]

    def _rerank_local(
        self, query: str, chunks: list[RetrievedChunk], top_n: int
    ) -> list[RetrievedChunk]:
        """Use a local cross-encoder model (no API key needed)."""
        try:
            from sentence_transformers import CrossEncoder

            if self._local_model is None:
                logger.info(f"Loading local reranker: {self.cfg.local_reranker_model}")
                self._local_model = CrossEncoder(self.cfg.local_reranker_model)

            pairs = [(query, chunk.chunk.text) for chunk in chunks]
            scores = self._local_model.predict(pairs)

            for chunk, score in zip(chunks, scores):
                chunk.rerank_score = float(score)

            chunks.sort(key=lambda x: x.rerank_score or 0, reverse=True)
            return chunks[:top_n]

        except ImportError:
            logger.warning("sentence-transformers CrossEncoder not available — using RRF scores")
            return sorted(chunks, key=lambda x: x.rrf_score, reverse=True)[:top_n]
        except Exception as e:
            logger.warning(f"Local rerank failed: {e} — using RRF scores")
            return sorted(chunks, key=lambda x: x.rrf_score, reverse=True)[:top_n]
