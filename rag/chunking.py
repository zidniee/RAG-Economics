"""Document chunking for financial records.

Contains helpers to turn transaction rows into compact textual chunks
suitable for embedding and retrieval.
"""
from __future__ import annotations

from typing import Dict, List, Iterable


def chunk_transactions(transactions: Iterable[Dict], max_chars: int = 256) -> List[str]:
    """Convert transactions into short human-readable chunks.

    Each transaction becomes a sentence like:
    "User spent $50.00 on Food at Grocery - 2024-05-01"
    Longer descriptions are truncated.
    """
    chunks: List[str] = []
    for t in transactions:
        try:
            tx_type = t.get("type", "expense")
            amt = float(t.get("amount", 0))
            category = t.get("category", "uncategorized")
            desc = (t.get("description") or "").strip()
            date = t.get("transaction_date") or t.get("date") or ""
            if tx_type == "income":
                s = f"Income ${amt:,.2f} — {category} on {date}. {desc}"
            else:
                s = f"Expense ${amt:,.2f} — {category} on {date}. {desc}"
            if len(s) > max_chars:
                s = s[: max_chars - 3] + "..."
            chunks.append(s)
        except Exception:
            continue
    return chunks


def chunk_by_category(transactions: Iterable[Dict]) -> List[str]:
    """Aggregate transactions by category and produce summary chunks."""
    from collections import defaultdict

    acc = defaultdict(lambda: {"count": 0, "total": 0.0})
    for t in transactions:
        try:
            cat = t.get("category", "uncategorized")
            amt = float(t.get("amount", 0))
            acc[cat]["count"] += 1
            acc[cat]["total"] += amt
        except Exception:
            continue

    chunks: List[str] = []
    for cat, stats in acc.items():
        chunks.append(f"Category {cat}: {stats['count']} transactions, total ${stats['total']:,.2f}")
    return chunks


def create_financial_context_chunks(financial_data: Dict) -> List[str]:
    """Create a combined set of chunks from various financial entities.

    Expects `financial_data` to contain keys like `transactions`, `budgets`, `goals`.
    """
    chunks: List[str] = []
    txs = financial_data.get("transactions") or []
    chunks.extend(chunk_transactions(txs))

    budgets = financial_data.get("budgets") or []
    for b in budgets:
        try:
            chunks.append(f"Budget {b.get('category')}: limit ${float(b.get('monthly_limit',0)):,.2f}")
        except Exception:
            continue

    goals = financial_data.get("goals") or []
    for g in goals:
        try:
            chunks.append(f"Goal {g.get('goal_name')}: {float(g.get('current_amount',0)):,.2f}/{float(g.get('target_amount',0)):,.2f}")
        except Exception:
            continue

    # add category summaries
    chunks.extend(chunk_by_category(txs))
    return chunks


__all__ = ["chunk_transactions", "chunk_by_category", "create_financial_context_chunks"]
