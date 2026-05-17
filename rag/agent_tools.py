"""Agent tools for LangGraph / ReAct style agent.

Provides safe SQL execution, schema introspection, financial analysis and budget recommendations,
and hybrid search glue.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import logging

import database_tools
from rag.retriever import HybridRetriever
from rag.graph_builder import FinancialGraphBuilder
from .vector_store import FinancialVectorStore

LOG = logging.getLogger(__name__)


def get_schema_info() -> str:
    """Return database schema info as text. Call before any SQL execution."""
    try:
        return database_tools.get_database_info()
    except Exception as e:
        LOG.exception("get_schema_info failed")
        return str(e)


def _is_safe_select(query: str) -> bool:
    """Basic safety check: allow only SELECT statements."""
    q = query.strip().lower()
    return q.startswith("select") and (";" not in q or q.strip().endswith(";") is False)


def execute_sql(query: str, params: Optional[tuple] = None) -> Dict[str, Any]:
    """Execute a read-only SQL query safely and return results.

    Returns dict with keys: success(bool), error(str|None), rows(list)
    """
    params = params or tuple()
    if not _is_safe_select(query):
        return {"success": False, "error": "Only SELECT queries are permitted.", "rows": []}
    try:
        rows = database_tools.execute_query(query, params)
        return {"success": True, "error": None, "rows": rows}
    except Exception as e:
        LOG.exception("execute_sql error")
        return {"success": False, "error": str(e), "rows": []}


def analyze_financial_health(user_id: int) -> Dict[str, Any]:
    """Return a simple financial health analysis for the user.

    Computes monthly income/expense, savings rate, and basic score.
    """
    try:
        # use latest month with user transactions; fallback to current month
        month_row = database_tools.execute_query(
            "SELECT IFNULL(MAX(strftime('%Y-%m', transaction_date)), strftime('%Y-%m','now')) AS month FROM transactions WHERE user_id = ?",
            (user_id,),
        )
        month = month_row[0].get("month") if month_row else None
        if not month:
            import sqlite3

            conn = sqlite3.connect(":memory:")
            cur = conn.cursor()
            cur.execute("SELECT strftime('%Y-%m', 'now')")
            month = cur.fetchone()[0]
            conn.close()

        income = database_tools.get_monthly_income(user_id, month)
        expense = database_tools.get_monthly_expense(user_id, month)
        cashflow = income - expense
        savings_rate = (cashflow / income * 100) if income > 0 else 0.0
        # simple scoring heuristics
        score = 50
        if savings_rate >= 20:
            score = 90
        elif savings_rate >= 10:
            score = 75
        elif savings_rate > 0:
            score = 60
        else:
            score = 30

        top_cats = database_tools.get_top_expense_categories(user_id, limit=3)
        return {
            "month": month,
            "income": income,
            "expense": expense,
            "cashflow": cashflow,
            "savings_rate": round(savings_rate, 2),
            "health_score": score,
            "top_expense_categories": top_cats,
        }
    except Exception as e:
        LOG.exception("analyze_financial_health failed")
        return {"error": str(e)}


def get_budget_recommendation(user_id: int) -> Dict[str, Any]:
    """Generate simple budget recommendations based on budgets and spending."""
    try:
        budgets = database_tools.get_budget_status(user_id)
        recs = []
        for b in budgets:
            limit = float(b.get("monthly_limit") or b.get("monthly_limit", 0))
            spent = float(b.get("spent") or 0)
            pct = (spent / limit * 100) if limit > 0 else 0
            if pct >= 100:
                recs.append({"category": b.get("category"), "advice": "Reduce spending immediately; over budget."})
            elif pct >= 80:
                recs.append({"category": b.get("category"), "advice": "Close to limit; watch this category."})
            else:
                recs.append({"category": b.get("category"), "advice": "Within limit."})
        return {"recommendations": recs}
    except Exception as e:
        LOG.exception("get_budget_recommendation failed")
        return {"error": str(e)}


def search_financial_context(query: str, user_id: int, embedding: Optional[List[float]] = None) -> Dict[str, Any]:
    """Search financial context using HybridRetriever. Returns vector+graph contexts."""
    try:
        # build graph
        gb = FinancialGraphBuilder()
        gb.build_from_database(user_id)
        vs = FinancialVectorStore(persist_path=Path("vector_store") / f"user_{user_id}")
        try:
            vs.load()
        except Exception:
            LOG.exception("search_financial_context: vector store load failed; continuing with empty store")
        hr = HybridRetriever(vector_store=vs, graph=gb)
        return hr.retrieve(query, user_id, embedding=embedding)
    except Exception as e:
        LOG.exception("search_financial_context failed")
        return {"error": str(e)}
