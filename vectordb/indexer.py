"""
vectordb/indexer.py

Takes Chunk objects → embeds them → upserts into Qdrant.
Also maintains the parallel BM25 index.

This is the bridge between the ingestors and the vector database.
"""
import uuid
from typing import Iterator
from tqdm import tqdm

from core.models import Chunk, ChunkType
from vectordb.client import get_db_client
from vectordb.schema import CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION
from retrieval.embedder import Embedder
from retrieval.bm25_index import BM25Index
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


# Map chunk types to their Qdrant collection
CHUNK_TYPE_TO_COLLECTION = {
    ChunkType.CODE_FUNCTION: CODE_COLLECTION,
    ChunkType.CODE_CLASS:    CODE_COLLECTION,
    ChunkType.CODE_MODULE:   CODE_COLLECTION,
    ChunkType.DOC_SECTION:   DOCS_COLLECTION,
    ChunkType.DOC_PAGE:      DOCS_COLLECTION,
    ChunkType.SOP_SECTION:   SOPS_COLLECTION,
    ChunkType.SOP_PAGE:      SOPS_COLLECTION,
    ChunkType.IMAGE_DESC:    IMAGE_COLLECTION,
}


class Indexer:
    """
    Embeds and indexes chunks into Qdrant + BM25.

    Usage:
        indexer = Indexer()
        indexer.index_chunks(list_of_chunks)  # Batch upsert
    """

    def __init__(self):
        self.db = get_db_client()
        self.embedder = Embedder()
        self.bm25 = BM25Index()
        self.batch_size = settings.embedding.batch_size

    def index_chunks(self, chunks: list[Chunk], show_progress: bool = True):
        """
        Main entry point. Takes a list of Chunks, embeds and indexes all of them.
        Groups chunks by collection for efficient batch upserts.
        """
        if not chunks:
            logger.warning("index_chunks called with empty list")
            return

        logger.info(f"Indexing {len(chunks)} chunks...")

        # Group by target collection
        by_collection: dict[str, list[Chunk]] = {
            CODE_COLLECTION:  [],
            DOCS_COLLECTION:  [],
            SOPS_COLLECTION:  [],
            IMAGE_COLLECTION: [],
        }
        for chunk in chunks:
            chunk.assign_stable_id()
            collection = CHUNK_TYPE_TO_COLLECTION.get(chunk.chunk_type, DOCS_COLLECTION)
            by_collection[collection].append(chunk)

        # Process each collection
        for collection_name, col_chunks in by_collection.items():
            if not col_chunks:
                continue
            logger.info(f"  {collection_name}: {len(col_chunks)} chunks")
            self._index_batch(col_chunks, collection_name, show_progress)

        # Rebuild BM25 index with all new chunks
        logger.info("Rebuilding BM25 index...")
        self.bm25.add_chunks(chunks)
        self.bm25.save()

        logger.info("Indexing complete.")

    def _index_batch(self, chunks: list[Chunk], collection_name: str, show_progress: bool):
        """Embed and upsert chunks in batches."""
        from qdrant_client.models import PointStruct

        total = len(chunks)
        progress = tqdm(total=total, desc=f"Indexing {collection_name}") if show_progress else None

        for i in range(0, total, self.batch_size):
            batch = chunks[i : i + self.batch_size]

            # Get text for each chunk
            texts = [chunk.text for chunk in batch]

            # Embed all texts at once (batch is fast)
            vectors = self.embedder.embed_batch(texts)

            # Build Qdrant point structs
            points = []
            for chunk, vector in zip(batch, vectors):
                point = PointStruct(
                    id=chunk.id,
                    vector=vector.tolist(),
                    payload=chunk.to_dict(),
                )
                points.append(point)

            # Upsert to Qdrant
            self.db.client.upsert(
                collection_name=collection_name,
                points=points,
            )

            if progress:
                progress.update(len(batch))

        if progress:
            progress.close()

    def index_stream(self, chunk_iterator: Iterator[Chunk], show_progress: bool = True):
        """
        Stream-index chunks from an iterator without loading all into memory.
        Good for large directories.
        """
        buffer = []
        total_indexed = 0

        for chunk in chunk_iterator:
            buffer.append(chunk)

            if len(buffer) >= self.batch_size * 4:  # Flush every 256 chunks
                self.index_chunks(buffer, show_progress=False)
                total_indexed += len(buffer)
                logger.info(f"Streamed {total_indexed} chunks so far...")
                buffer = []

        # Flush remaining
        if buffer:
            self.index_chunks(buffer, show_progress)
            total_indexed += len(buffer)

        logger.info(f"Stream indexing complete. Total: {total_indexed} chunks.")

    def delete_file(self, source_file: str):
        """
        Remove all chunks from a specific file across all collections.
        Called by the git hook when a file changes or is deleted.
        """
        for collection in [CODE_COLLECTION, DOCS_COLLECTION, SOPS_COLLECTION, IMAGE_COLLECTION]:
            self.db.delete_by_source_file(collection, source_file)
        # Remove from BM25 too
        self.bm25.remove_by_source_file(source_file)
        self.bm25.save()
