"""
retrieval/embedder.py

Sentence-transformer embedding model.
CRITICAL: The model is locked to all-MiniLM-L6-v2.
Changing this model requires a full re-index of all collections.
"""
import numpy as np
from typing import Union
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Embedder:
    """
    Wraps sentence-transformers for text embedding.
    Produces 384-dimensional vectors (for all-MiniLM-L6-v2).

    Usage:
        embedder = Embedder()
        vector = embedder.embed("def authenticate_user(...")
        vectors = embedder.embed_batch(["text1", "text2", ...])
    """

    def __init__(self):
        self.cfg = settings.embedding
        self._model = None

    @property
    def model(self):
        """Lazy-load the model on first use."""
        if self._model is None:
            self._load_model()
        return self._model

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.cfg.model_name}")
            self._model = SentenceTransformer(
                self.cfg.model_name,
                device=self.cfg.device,
            )
            logger.info(f"Embedding model loaded. Dim: {self._model.get_sentence_embedding_dimension()}")
        except ImportError:
            raise ImportError(
                "sentence-transformers not installed.\n"
                "Run: pip install sentence-transformers"
            )

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text string. Returns shape (384,)."""
        return self.model.encode(
            text,
            normalize_embeddings=True,  # Normalize for cosine similarity
            show_progress_bar=False,
        )

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """
        Embed a list of texts. Returns shape (N, 384).
        Batch processing is much faster than one-by-one.
        """
        return self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    @property
    def dim(self) -> int:
        """Vector dimension — must match QdrantConfig.vector_dim."""
        return self.model.get_sentence_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self.cfg.model_name

    @property
    def model_version(self) -> str:
        return self.cfg.model_version
