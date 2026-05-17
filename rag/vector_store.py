"""Vector store implementation using FAISS with numpy fallback.

Stores embeddings in-memory and supports add/search operations.
Metadata is kept alongside embeddings.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import faiss
except Exception:  # pragma: no cover - faiss may not be available
    faiss = None

from pathlib import Path
import json


class FinancialVectorStore:
    def __init__(self, dimension: int = 384, persist_path: Optional[Path] = None):
        self.dimension = dimension
        self.persist_path = Path(persist_path) if persist_path else None
        self.metadatas: List[Dict[str, Any]] = []

        if faiss is not None:
            self.index = faiss.IndexFlatIP(dimension)
        else:
            self.index = None
            self._embeddings = np.zeros((0, dimension), dtype=np.float32)

    def _ensure_embeddings_array(self, emb: np.ndarray) -> None:
        if getattr(self, "_embeddings", None) is None:
            self._embeddings = emb
        else:
            self._embeddings = np.vstack([self._embeddings, emb])

    def add_documents(self, embeddings: List[List[float]], metadatas: List[Dict[str, Any]]):
        """Add embeddings and corresponding metadata to the store."""
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        if arr.shape[1] != self.dimension:
            raise ValueError("Embedding dimension mismatch")

        if self.index is not None:
            # normalize for cosine similarity if needed
            faiss.normalize_L2(arr)
            self.index.add(arr)
        else:
            # normalize
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
            self._ensure_embeddings_array(arr)

        self.metadatas.extend(metadatas)

    def similarity_search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        """Return top-k metadata with similarity scores for query embedding."""
        q = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dimension:
            raise ValueError("Query embedding dimension mismatch")

        if self.index is not None:
            faiss.normalize_L2(q)
            distances, indices = self.index.search(q, top_k)
            results: List[Dict[str, Any]] = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0 or idx >= len(self.metadatas):
                    continue
                results.append({"score": float(dist), "metadata": self.metadatas[idx]})
            return results
        else:
            if getattr(self, "_embeddings", None) is None or len(self.metadatas) == 0:
                return []
            # cosine similarity
            qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-12)
            sims = (self._embeddings @ qn.T).squeeze()
            idxs = np.argsort(-sims)[:top_k]
            return [{"score": float(sims[i]), "metadata": self.metadatas[i]} for i in idxs]

    def get_store_info(self) -> Dict[str, Any]:
        count = len(self.metadatas)
        return {"dimension": self.dimension, "count": count}

    def persist(self, path: Optional[Path] = None) -> None:
        path = Path(path or self.persist_path or "vector_store")
        path.mkdir(parents=True, exist_ok=True)
        meta_file = path / "metadatas.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(self.metadatas, f)
        if self.index is None:
            np.save(path / "embeddings.npy", getattr(self, "_embeddings", np.zeros((0, self.dimension))))
        else:
            # faiss write
            faiss.write_index(self.index, str(path / "faiss.index"))

    def load(self, path: Optional[Path] = None) -> None:
        path = Path(path or self.persist_path or "vector_store")
        meta_file = path / "metadatas.json"
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                self.metadatas = json.load(f)
        if self.index is None:
            emb_file = path / "embeddings.npy"
            if emb_file.exists():
                self._embeddings = np.load(emb_file)
        else:
            idx_file = path / "faiss.index"
            if idx_file.exists():
                self.index = faiss.read_index(str(idx_file))


__all__ = ["FinancialVectorStore"]
