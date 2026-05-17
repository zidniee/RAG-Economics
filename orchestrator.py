"""High-level orchestrator for the data flow pipeline (Phase 9).

Provides a single `process_user_query` function that demonstrates the
intended sequence: schema -> retrieval -> optional SQL -> analysis -> synth.
This module is lightweight and intended for testing and documentation.
"""
from typing import Any, Dict

from rag.agent_tools import get_schema_info, execute_sql, analyze_financial_health, get_budget_recommendation, search_financial_context


def process_user_query(user_id: int, user_query: str) -> Dict[str, Any]:
    """Run the standard GraphRAG processing pipeline for a user query.

    Returns a structured dict with tool outputs and final_response.
    """
    result: Dict[str, Any] = {"tool_calls": []}

    # 1. Schema
    schema = get_schema_info()
    result["tool_calls"].append({"name": "get_schema_info", "output": schema})

    # 2. Hybrid retrieval (vector + graph)
    context = search_financial_context(user_query, user_id)
    result["tool_calls"].append({"name": "search_financial_context", "output": context})

    # 3. Decide if SQL is needed (basic heuristic)
    q = user_query.lower()
    sql_hints = [
        "sum",
        "total",
        "berapa",
        "how much",
        "biggest",
        "largest",
        "top",
        "category",
        "kategori",
        "pengeluaran terbesar",
        "largest expense",
        "what category",
    ]
    needs_sql = any(k in q for k in sql_hints) or "berapa" in q

    sql_output = None
    sql_query = None
    if needs_sql:
        sql_query = (
            f"SELECT category, SUM(amount) as total FROM transactions WHERE user_id = {user_id} AND type='expense' "
            "AND strftime('%Y-%m', transaction_date)=strftime('%Y-%m','now') GROUP BY category ORDER BY total DESC LIMIT 5;"
        )
        sql_output = execute_sql(sql_query)
        result["tool_calls"].append({"name": "execute_sql", "query": sql_query, "output": sql_output})

    # 4. Analysis
    analysis = analyze_financial_health(user_id)
    result["tool_calls"].append({"name": "analyze_financial_health", "output": analysis})

    recommendations = get_budget_recommendation(user_id)
    result["tool_calls"].append({"name": "get_budget_recommendation", "output": recommendations})

    # 5. Simple synthesis
    parts = ["I inspected your schema and retrieved contextual information."]
    if sql_output and sql_output.get("success") and sql_output.get("rows"):
        top = sql_output["rows"][0]
        parts.append(f"Top category this month: {top.get('category')} — {top.get('total')}")
    else:
        parts.append("I used hybrid retrieval to gather relevant transactions and graph context.")

    parts.append("Financial health:\n" + str(analysis))
    parts.append("Recommendations:\n" + str(recommendations))

    result["final_response"] = "\n\n".join(parts)
    result["sql_query"] = sql_query
    result["query_results"] = sql_output
    result["context"] = context

    return result


if __name__ == "__main__":
    out = process_user_query(1, "Berapa pengeluaran terbesar saya bulan ini?")
    print(out["final_response"])
