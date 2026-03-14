"""
adapters/router.py

Semantic router — classifies a developer prompt to the correct adapter.

Two modes:
  1. "sklearn" — fast, lightweight, good enough for most cases
  2. "llm"     — uses Claude/GPT to reason about which adapter to use

The router is trained on labeled examples:
  (prompt text, adapter_name) pairs
  e.g. ("why is this function returning null", "bugfixer")

Without a trained model, it falls back to a keyword-based heuristic.
"""
import json
import pickle
from pathlib import Path
from typing import Optional
from core.models import RouterPrediction
from configs import settings
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Keyword heuristic (no training required) ─────────────────────────────────
KEYWORD_RULES = {
    "bugfixer": [
        "bug", "fix", "error", "broken", "crash", "fails", "exception",
        "not working", "issue", "problem", "wrong", "incorrect", "unexpected",
        "traceback", "stacktrace", "null", "none", "undefined", "typeerror",
        "keyerror", "attributeerror", "indexerror", "timeout", "regression",
    ],
    "unit_test_generator": [
        "test", "unit test", "write tests", "testing", "coverage",
        "pytest", "junit", "mocha", "jest", "spec", "assert",
        "test case", "test suite", "mock", "stub",
    ],
    "docs_generator": [
        "document", "docs", "docstring", "comment", "explain",
        "readme", "description", "annotate", "javadoc", "jsdoc",
        "add docs", "no docs", "undocumented",
    ],
    "api_integrator": [
        "api", "endpoint", "rest", "http", "request", "response",
        "integrate", "connect", "webhook", "sdk", "client",
        "openapi", "swagger", "grpc", "graphql",
    ],
    "code_styler": [
        "refactor", "clean", "style", "format", "lint", "improve",
        "rewrite", "readable", "best practice", "convention",
        "pylint", "eslint", "checkstyle", "code review",
    ],
    "architecture_guard": [
        "diagram", "architecture", "component", "sequence", "flowchart", "uml",
        "data flow", "pipeline", "mismatch", "align", "alignment", "implementation",
        "missing step", "missing pipeline", "architectural", "router", "handler chain",
        "according to diagram", "compare code", "compare implementation",
    ],
}


class AdapterRouter:
    """
    Classifies a developer prompt to the most appropriate adapter.

    Usage:
        router = AdapterRouter()

        # Before training: uses keyword heuristic
        pred = router.predict("fix the login timeout bug")
        # RouterPrediction(adapter_name='bugfixer', confidence=0.8)

        # After training:
        router.train(labeled_examples)
        router.save()
    """

    def __init__(self):
        self.cfg = settings.router
        self._sklearn_model = None
        self._embedder = None
        self._model_loaded = False

    def predict(self, prompt: str, context: str = "") -> RouterPrediction:
        """
        Predict the best adapter for this prompt.

        Args:
            prompt:  Developer's query
            context: Optional retrieved context (first few chunks as text)

        Returns:
            RouterPrediction with adapter_name and confidence
        """
        combined = f"{prompt} {context}".strip()

        # Try trained model first
        if self.cfg.router_model_path.exists() and not self._model_loaded:
            self._load_model()

        if self._sklearn_model is not None:
            return self._predict_sklearn(combined)
        else:
            return self._predict_keywords(combined)

    def _predict_sklearn(self, text: str) -> RouterPrediction:
        """Use trained sklearn classifier."""
        try:
            embedding = self._get_embedder().embed(text).reshape(1, -1)
            probs = self._sklearn_model.predict_proba(embedding)[0]
            classes = self._sklearn_model.classes_
            best_idx = probs.argmax()
            best_adapter = classes[best_idx]
            confidence = float(probs[best_idx])

            fallback = confidence < self.cfg.confidence_threshold

            return RouterPrediction(
                adapter_name=best_adapter,
                confidence=confidence,
                fallback_to_base=fallback,
                reasoning=f"sklearn classifier (confidence: {confidence:.2f})",
            )
        except Exception as e:
            logger.warning(f"sklearn router failed: {e} — using keyword fallback")
            return self._predict_keywords(text)

    def _predict_keywords(self, text: str) -> RouterPrediction:
        """
        Simple keyword heuristic — works without training.
        Counts keyword hits per adapter type and picks the winner.
        """
        text_lower = text.lower()
        scores = {}

        for adapter, keywords in KEYWORD_RULES.items():
            score = sum(1 for kw in keywords if kw in text_lower)
            scores[adapter] = score

        if max(scores.values()) == 0:
            # No keywords matched — default to bugfixer (most common task)
            return RouterPrediction(
                adapter_name="bugfixer",
                confidence=0.3,
                fallback_to_base=True,
                reasoning="No keywords matched — defaulting to bugfixer",
            )

        best_adapter = max(scores, key=scores.__getitem__)
        total = sum(scores.values())
        confidence = scores[best_adapter] / total if total > 0 else 0.3

        return RouterPrediction(
            adapter_name=best_adapter,
            confidence=confidence,
            fallback_to_base=confidence < self.cfg.confidence_threshold,
            reasoning=f"keyword match (score: {scores[best_adapter]}/{total})",
        )

    def train(self, labeled_examples: list[tuple[str, str]]):
        """
        Train a sklearn LogisticRegression classifier on labeled examples.

        Args:
            labeled_examples: list of (prompt_text, adapter_name) tuples

        Requires at least ~50 examples per adapter for decent accuracy.
        """
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import Pipeline
            import numpy as np
        except ImportError:
            raise ImportError("scikit-learn not installed. Run: pip install scikit-learn")

        if len(labeled_examples) < 10:
            raise ValueError(
                f"Need at least 10 labeled examples to train router, got {len(labeled_examples)}.\n"
                f"The keyword heuristic works fine until you have enough examples."
            )

        logger.info(f"Training router on {len(labeled_examples)} examples...")
        embedder = self._get_embedder()

        texts, labels = zip(*labeled_examples)
        X = embedder.embed_batch(list(texts))
        y = list(labels)

        model = LogisticRegression(
            max_iter=1000,
            C=1.0,
            multi_class="multinomial",
        )
        model.fit(X, y)
        self._sklearn_model = model

        # Evaluate on training data (rough check)
        train_acc = model.score(X, y)
        logger.info(f"Router training accuracy: {train_acc:.2%}")
        logger.info(f"Classes: {model.classes_}")

    def save(self):
        """Save trained model to disk."""
        if self._sklearn_model is None:
            raise ValueError("No trained model to save")
        self.cfg.router_model_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cfg.router_model_path, "wb") as f:
            pickle.dump(self._sklearn_model, f)
        logger.info(f"Router model saved to {self.cfg.router_model_path}")

    def _load_model(self):
        try:
            with open(self.cfg.router_model_path, "rb") as f:
                self._sklearn_model = pickle.load(f)
            self._model_loaded = True
            logger.info("Router classifier loaded")
        except Exception as e:
            logger.warning(f"Could not load router model: {e}")
            self._model_loaded = True  # Don't retry

    def _get_embedder(self):
        if self._embedder is None:
            from retrieval.embedder import Embedder
            self._embedder = Embedder()
        return self._embedder
