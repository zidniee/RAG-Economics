"""Populate vector store from database financial data.

Usage: import and call `populate(user_id=1, persist_path='vector_store')`
This script will:
 - load transactions/budgets/goals for a user
 - chunk them into short texts
 - embed in batches via `EmbeddingService` (fallback to deterministic random embeddings if missing)
 - add to `FinancialVectorStore` and persist to disk
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Dict, Any

import numpy as np

# Ensure project root is importable when this script is executed directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from database_tools import get_transactions, execute_query, init_database, seed_sample_data
from rag.chunking import create_financial_context_chunks
from rag.vector_store import FinancialVectorStore

try:
    from embeddings import EmbeddingService
except Exception:  # pragma: no cover - optional dependency
    EmbeddingService = None

LOG = logging.getLogger(__name__)


def _get_financial_data(user_id: int) -> Dict[str, Any]:
    txs = get_transactions(user_id)
    budgets = execute_query("SELECT * FROM budgets WHERE user_id = ?", (user_id,))
    goals = execute_query("SELECT * FROM financial_goals WHERE user_id = ?", (user_id,))
    return {"transactions": txs, "budgets": budgets, "goals": goals}


def _deterministic_random_embeddings(texts: List[str], dim: int = 384) -> List[List[float]]:
    """Fallback embedding generator when sentence-transformers is unavailable.

    Uses a deterministic hash -> seed to produce stable vectors across runs.
    """
    out = []
    for t in texts:
        h = abs(hash(t)) % (2 ** 32)
        rng = np.random.RandomState(h)
        v = rng.rand(dim).astype(np.float32)
        # normalize
        v = v / (np.linalg.norm(v) + 1e-12)
        out.append(v.tolist())
    return out


def populate(user_id: int = 1, persist_path: str | Path | None = None, batch_size: int = 64) -> Dict[str, Any]:
    init_database()
    seed_sample_data()

    data = _get_financial_data(user_id)
    chunks = create_financial_context_chunks(data)

    if not chunks:
        LOG.info("No chunks to index for user %s", user_id)
        return {"status": "no_data"}

    # Prepare embeddings
    force_fallback = os.environ.get("FORCE_FALLBACK_EMBEDDINGS", "").strip().lower() in {"1", "true", "yes"}

    if EmbeddingService is not None and not force_fallback:
        svc = EmbeddingService()
        # detect dimension from single embed
        sample = svc.embed_text(chunks[0])
        dim = len(sample)
        vecs: List[List[float]] = []
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vecs.extend(svc.embed_batch(batch))
    else:
        LOG.warning("sentence-transformers not available; using deterministic fallback embeddings")
        dim = 384
        vecs = _deterministic_random_embeddings(chunks, dim=dim)

    # Build metadata
    metadatas: List[Dict[str, Any]] = []
    for idx, txt in enumerate(chunks):
        metadatas.append({"user_id": user_id, "text": txt, "chunk_id": idx})

    store_path = Path(persist_path or f"vector_store/user_{user_id}")
    store = FinancialVectorStore(dimension=dim, persist_path=store_path)
    store.add_documents(vecs, metadatas)
    store.persist(store_path)

    info = store.get_store_info()
    LOG.info("Persisted vector store to %s: %s", store_path, info)
    return {"status": "ok", "path": str(store_path), "info": info}


def _main():
    p = argparse.ArgumentParser()
    p.add_argument("--user", type=int, default=1)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--batch", type=int, default=64)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO)
    res = populate(user_id=args.user, persist_path=args.out, batch_size=args.batch)
    print(res)


if __name__ == "__main__":
    _main()
