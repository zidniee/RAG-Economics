"""Embeddings service using SentenceTransformers.

Provides a simple wrapper to create embeddings for text and batches.
Prefer local SentenceTransformer model; can be replaced with remote
embeddings by swapping the implementation.
"""
from __future__ import annotations

from typing import List

import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - model missing
    SentenceTransformer = None


class EmbeddingService:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        if SentenceTransformer is None:
            raise ImportError("sentence-transformers is not installed")
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> List[float]:
        """Return embedding for a single text as list[float]."""
        emb = self.model.encode(text)
        return emb.tolist()

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Return embeddings for a list of texts."""
        arr = self.model.encode(texts, show_progress_bar=False)
        return [a.tolist() for a in np.asarray(arr)]


__all__ = ["EmbeddingService"]
