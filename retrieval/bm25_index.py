"""
retrieval/bm25_index.py

BM25 keyword search index that runs in parallel with Qdrant dense search.
"""
import pickle
from pathlib import Path
from typing import Any

from core.models import Chunk, ChunkType
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class BM25Index:
    """
    Maintains a BM25 index over all indexed chunks.

    The index maps query tokens to ranked (chunk_id, score) pairs.
    """

    def __init__(self):
        self.cfg = settings.bm25
        self._bm25 = None
        self._chunk_ids: list[str] = []
        self._corpus: list[str] = []
        self._source_files: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._loaded = False

    def add_chunks(self, new_chunks: list[Chunk]):
        """
        Add or refresh chunks in the BM25 corpus, then rebuild the index.
        """
        self._ensure_loaded()
        existing_positions = {chunk_id: i for i, chunk_id in enumerate(self._chunk_ids)}

        for chunk in new_chunks:
            metadata = self._make_metadata(chunk)
            if chunk.id in existing_positions:
                idx = existing_positions[chunk.id]
                self._corpus[idx] = chunk.text
                self._source_files[idx] = chunk.source_file or ""
                self._metadatas[idx] = metadata
            else:
                self._chunk_ids.append(chunk.id)
                self._corpus.append(chunk.text)
                self._source_files.append(chunk.source_file or "")
                self._metadatas.append(metadata)
                existing_positions[chunk.id] = len(self._chunk_ids) - 1

        self._rebuild()

    def search(
        self,
        query: str,
        top_k: int = 20,
        collections: list[str] | None = None,
        filters: dict | None = None,
    ) -> list[tuple[str, float]]:
        """
        Search the BM25 index.
        Returns a list of (chunk_id, bm25_score) sorted by score descending.
        """
        if self._bm25 is None:
            self._ensure_loaded()
        if self._bm25 is None:
            logger.warning("BM25 index not loaded - returning empty results")
            return []

        tokens = self._tokenize(query)
        if not tokens:
            return []

        scores = self._bm25.get_scores(tokens)

        import numpy as np

        ranked_indices = np.argsort(scores)[::-1]
        allowed_collections = set(collections or [])
        active_filters = filters or {}

        results = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0:
                break

            metadata = self._metadata_at(idx)
            if not self._matches(metadata, allowed_collections, active_filters):
                continue

            results.append((self._chunk_ids[idx], score))
            if len(results) >= top_k:
                break

        return results

    def remove_by_source_file(self, source_file: str):
        """Remove all chunks from a specific file from the index."""
        self._ensure_loaded()
        indices_to_remove = {
            i for i, sf in enumerate(self._source_files) if sf == source_file
        }
        if not indices_to_remove:
            return

        self._chunk_ids = [c for i, c in enumerate(self._chunk_ids) if i not in indices_to_remove]
        self._corpus = [c for i, c in enumerate(self._corpus) if i not in indices_to_remove]
        self._source_files = [c for i, c in enumerate(self._source_files) if i not in indices_to_remove]
        self._metadatas = [c for i, c in enumerate(self._metadatas) if i not in indices_to_remove]

        self._rebuild()
        logger.info(f"Removed {len(indices_to_remove)} chunks from BM25 for file: {source_file}")

    def save(self):
        """Persist the index to disk."""
        self.cfg.index_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "bm25": self._bm25,
            "chunk_ids": self._chunk_ids,
            "corpus": self._corpus,
            "source_files": self._source_files,
            "metadatas": self._metadatas,
        }
        with open(self.cfg.index_path, "wb") as f:
            pickle.dump(data, f)
        logger.info(f"BM25 index saved to {self.cfg.index_path}")

    def _ensure_loaded(self):
        """Load persisted state once, if it exists."""
        if self._loaded:
            return
        if self.cfg.index_path.exists():
            self._try_load_existing()
        else:
            self._loaded = True

    def _try_load_existing(self):
        """Load existing index data to merge with new chunks."""
        if not self.cfg.index_path.exists():
            self._loaded = True
            return

        try:
            with open(self.cfg.index_path, "rb") as f:
                data = pickle.load(f)
            self._bm25 = data.get("bm25")
            self._chunk_ids = data.get("chunk_ids", [])
            self._corpus = data.get("corpus", [])
            self._source_files = data.get("source_files", [])
            self._metadatas = data.get("metadatas", [])
            self._normalize_loaded_state()
            self._loaded = True
            logger.debug(f"Loaded BM25 index: {len(self._chunk_ids)} documents")
        except Exception as e:
            logger.warning(f"Could not load BM25 index from disk: {e}")
            self._loaded = True

    def _normalize_loaded_state(self):
        """Backfill metadata when loading older BM25 pickle files."""
        if len(self._metadatas) >= len(self._chunk_ids):
            return

        for idx in range(len(self._metadatas), len(self._chunk_ids)):
            source_file = self._source_files[idx] if idx < len(self._source_files) else ""
            self._metadatas.append({
                "source_file": source_file,
                "collection": self._infer_collection_from_source_file(source_file),
            })

    def _rebuild(self):
        """Rebuild the BM25 model from the current corpus."""
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            logger.warning(
                "rank-bm25 not installed - BM25 search disabled.\n"
                "Run: pip install rank-bm25"
            )
            self._bm25 = None
            return

        if not self._corpus:
            self._bm25 = None
            return

        tokenized_corpus = [self._tokenize(text) for text in self._corpus]
        self._bm25 = BM25Okapi(
            tokenized_corpus,
            k1=self.cfg.k1,
            b=self.cfg.b,
        )
        logger.info(f"BM25 index rebuilt with {len(self._corpus)} documents")

    def _make_metadata(self, chunk: Chunk) -> dict[str, Any]:
        return {
            "collection": self._infer_collection_from_chunk(chunk),
            "chunk_type": chunk.chunk_type.value if isinstance(chunk.chunk_type, ChunkType) else str(chunk.chunk_type),
            "source_file": chunk.source_file,
            "source_repo": chunk.source_repo,
            "language": chunk.language,
            "function_name": chunk.function_name,
            "class_name": chunk.class_name,
            "doc_title": chunk.doc_title,
            "section_header": chunk.section_header,
            "image_path": chunk.image_path,
        }

    def _metadata_at(self, idx: int) -> dict[str, Any]:
        if idx < len(self._metadatas):
            return self._metadatas[idx]
        source_file = self._source_files[idx] if idx < len(self._source_files) else ""
        return {
            "source_file": source_file,
            "collection": self._infer_collection_from_source_file(source_file),
        }

    def _matches(
        self,
        metadata: dict[str, Any],
        collections: set[str],
        filters: dict[str, Any],
    ) -> bool:
        if collections and metadata.get("collection") not in collections:
            return False

        for key, value in filters.items():
            if value in (None, ""):
                continue
            if metadata.get(key) != value:
                return False
        return True

    def _infer_collection_from_chunk(self, chunk: Chunk) -> str:
        chunk_type = chunk.chunk_type.value if isinstance(chunk.chunk_type, ChunkType) else str(chunk.chunk_type)
        if chunk_type in {
            ChunkType.CODE_FUNCTION.value,
            ChunkType.CODE_CLASS.value,
            ChunkType.CODE_MODULE.value,
        }:
            return settings.qdrant.code_collection
        if chunk_type in {ChunkType.DOC_SECTION.value, ChunkType.DOC_PAGE.value}:
            return settings.qdrant.docs_collection
        if chunk_type in {ChunkType.SOP_SECTION.value, ChunkType.SOP_PAGE.value}:
            return settings.qdrant.sops_collection
        return settings.qdrant.images_collection

    def _infer_collection_from_source_file(self, source_file: str) -> str:
        ext = Path(source_file).suffix.lower()
        all_code_exts = {
            extension
            for extensions in settings.code_chunk.language_extensions.values()
            for extension in extensions
        }
        if ext in all_code_exts:
            return settings.qdrant.code_collection
        if ext in settings.doc_chunk.supported_formats:
            return settings.qdrant.docs_collection
        if ext in settings.vlm.supported_formats:
            return settings.qdrant.images_collection
        return settings.qdrant.docs_collection

    def _tokenize(self, text: str) -> list[str]:
        """
        Tokenize text for BM25.
        Split on whitespace and punctuation, lowercase, remove empties.
        """
        import re

        tokens = re.split(r"[\s\W_]+", text.lower())
        return [t for t in tokens if len(t) > 1]

    @property
    def doc_count(self) -> int:
        return len(self._chunk_ids)
