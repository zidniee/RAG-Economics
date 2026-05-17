"""GraphRAG agent orchestration and LangGraph / ReAct tool registration.

This module prefers a real LangGraph + Google Gemini setup when available.
If the optional dependencies or API key are missing, it falls back to a
schema-first local agent that still uses the same tool layer.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

try:
    from prompts.system_prompt import get_system_prompt, get_tool_specs

    FINANCIAL_SYSTEM_PROMPT = get_system_prompt()
except Exception:
    FINANCIAL_SYSTEM_PROMPT = (
        "You are an intelligent AI Financial Management Assistant. Always retrieve schema first before querying."
    )

    def get_tool_specs() -> str:
        return ""

from rag.agent_tools import (
    analyze_financial_health,
    execute_sql,
    get_budget_recommendation,
    get_schema_info,
    search_financial_context,
)

LOG = logging.getLogger(__name__)


def _fmt_money(value: Any) -> str:
    try:
        num = float(value or 0)
        return f"Rp {num:,.0f}"
    except Exception:
        return str(value)


def _format_health_summary(analysis: Dict[str, Any]) -> str:
    if not isinstance(analysis, dict):
        return "Financial health data is unavailable."
    month = analysis.get("month", "-")
    income = _fmt_money(analysis.get("income", 0))
    expense = _fmt_money(analysis.get("expense", 0))
    cashflow = _fmt_money(analysis.get("cashflow", 0))
    score = analysis.get("health_score", "-")
    lines = [
        f"- Month: {month}",
        f"- Income: {income}",
        f"- Expense: {expense}",
        f"- Cashflow: {cashflow}",
        f"- Health score: {score}",
    ]
    top = analysis.get("top_expense_categories") or []
    if top:
        lines.append("- Top expense categories:")
        for row in top[:3]:
            lines.append(f"  - {row.get('category', '-')} : {_fmt_money(row.get('total_spent', row.get('total', 0)))}")
    return "\n".join(lines)


def _format_recommendations(rec_payload: Dict[str, Any]) -> str:
    if not isinstance(rec_payload, dict):
        return "No recommendations available."
    recs = rec_payload.get("recommendations") or []
    if not recs:
        return "No active budget recommendations yet. Add budgets to get category-level guidance."
    lines = []
    for rec in recs:
        lines.append(f"- {rec.get('category', '-')}: {rec.get('advice', '')}")
    return "\n".join(lines)


class GraphRAGAgent:
    """Fallback agent that orchestrates tools in a ReAct-like flow."""

    def __init__(self, system_prompt: Optional[str] = None):
        self.system_prompt = system_prompt or FINANCIAL_SYSTEM_PROMPT

    def _last_user_message(self, messages: List[Dict[str, Any]]) -> str:
        for m in reversed(messages or []):
            if m.get("role") == "user":
                return m.get("content", "")
        return ""

    def _synthesize_with_gemini(
        self,
        user_query: str,
        analysis: Dict[str, Any],
        recommendations: Dict[str, Any],
        sql_result: Optional[Dict[str, Any]],
        context: Dict[str, Any],
    ) -> Optional[str]:
        """Use Gemini directly for final answer synthesis when API key is available.

        This keeps responses natural even when LangGraph path is unavailable.
        """
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            return None

        try:
            import google.generativeai as genai

            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-2.5-flash")

            safe_sql_rows = []
            if isinstance(sql_result, dict) and sql_result.get("success"):
                safe_sql_rows = sql_result.get("rows") or []

            payload = {
                "query": user_query,
                "analysis": analysis,
                "recommendations": recommendations,
                "sql_rows": safe_sql_rows,
                "graph_nodes": (context or {}).get("combined", {}).get("graph_nodes", 0),
                "vector_hits": (context or {}).get("combined", {}).get("vector_count", 0),
            }
            tool_specs = get_tool_specs() if callable(get_tool_specs) else ""
            prompt = (
                f"{self.system_prompt}\n\n"
                "Additional runtime instructions:\n"
                "- Jawab dalam Bahasa Indonesia, ringkas, jelas, dan actionable.\n"
                "- Jika user menyatakan transaksi baru, jelaskan bahwa perlu konfirmasi/simpan ke database.\n"
                "- Jangan halusinasi angka di luar data yang diberikan.\n"
                "- Gunakan konteks SQL + GraphRAG sebagai sumber kebenaran.\n"
                f"- Tool reference:\n{tool_specs}\n\n"
                f"Data JSON:\n{json.dumps(payload, ensure_ascii=False)}\n\n"
                "Output format:\n"
                "1) Ringkasan singkat\n"
                "2) Insight utama berbasis data\n"
                "3) Saran tindakan konkret"
            )

            response = model.generate_content(prompt)
            text = getattr(response, "text", None)
            if text and text.strip():
                return text.strip()
        except Exception as exc:
            LOG.warning("Gemini synthesis unavailable in fallback agent: %s", exc)
        return None

    def invoke(self, state: Dict[str, Any]) -> Dict[str, Any]:
        messages: List[Dict[str, Any]] = state.get("messages", [])
        user_id: int = int(state.get("user_id", 1))
        query = self._last_user_message(messages)

        tool_calls: List[Dict[str, Any]] = []

        try:
            schema = get_schema_info()
            tool_calls.append({"name": "get_schema_info", "output": schema})

            context = search_financial_context(query, user_id)
            tool_calls.append({"name": "search_financial_context", "output": context})

            sql_query: Optional[str] = None
            sql_result: Optional[Dict[str, Any]] = None
            lower_q = query.lower()
            sql_hints = [
                "sum",
                "total",
                "how much",
                "berapa",
                "biggest",
                "largest",
                "top",
                "what did i spend",
                "jumlah",
                "category",
                "kategori",
                "pengeluaran terbesar",
                "largest expense",
                "what category",
            ]
            needs_sql = any(k in lower_q for k in sql_hints) or "berapa" in lower_q

            if needs_sql:
                sql_query = (
                    "SELECT category, SUM(amount) AS total "
                    f"FROM transactions WHERE user_id = {user_id} AND type='expense' "
                    "AND strftime('%Y-%m', transaction_date)=strftime('%Y-%m','now') "
                    "GROUP BY category ORDER BY total DESC LIMIT 5;"
                )
                sql_result = execute_sql(sql_query)
                tool_calls.append({"name": "execute_sql", "query": sql_query, "output": sql_result})

            analysis = analyze_financial_health(user_id)
            tool_calls.append({"name": "analyze_financial_health", "output": analysis})

            recommendations = get_budget_recommendation(user_id)
            tool_calls.append({"name": "get_budget_recommendation", "output": recommendations})

            parts: List[str] = ["I reviewed your schema and recent financial context."]

            if sql_result and isinstance(sql_result, dict) and sql_result.get("success") and sql_result.get("rows"):
                rows = sql_result.get("rows", [])
                top = rows[0]
                parts.append(f"Top expense category this month: {top.get('category')} — total {top.get('total')}")
            elif isinstance(context, dict) and context.get("graph_context"):
                parts.append("I found relevant transactions and categories in your graph context to help answer this.")
            else:
                parts.append("I used contextual retrieval because the question did not require a numeric SQL result.")

            parts.append("Financial health summary:\n" + _format_health_summary(analysis))
            parts.append("Recommendations:\n" + _format_recommendations(recommendations))

            final_response = "\n\n".join(parts)

            # Prefer LLM synthesis when Gemini key/client is available.
            llm_response = self._synthesize_with_gemini(
                user_query=query,
                analysis=analysis,
                recommendations=recommendations,
                sql_result=sql_result,
                context=context if isinstance(context, dict) else {},
            )
            if llm_response:
                final_response = llm_response

            return {
                "final_response": final_response,
                "sql_query": sql_query,
                "query_results": sql_result,
                "tool_calls": tool_calls,
                "graph_context": context.get("graph_context") if isinstance(context, dict) else context,
                "vector_context": context.get("vector_context") if isinstance(context, dict) else None,
                "financial_analysis": analysis,
                "recommendations": recommendations,
            }

        except Exception as exc:  # pragma: no cover - surface errors
            LOG.exception("Fallback agent failed")
            return {
                "final_response": "I encountered an error while processing your request.",
                "error": str(exc),
                "tool_calls": tool_calls,
            }


def _build_tool_wrappers():
    """Return LangChain tool wrappers when available, otherwise raw callables."""
    try:
        from langchain_core.tools import tool

        @tool("get_schema_info")
        def _get_schema_info() -> str:
            return get_schema_info()

        @tool("execute_sql")
        def _execute_sql(query: str) -> Dict[str, Any]:
            return execute_sql(query)

        @tool("analyze_financial_health")
        def _analyze_financial_health(user_id: int = 1) -> Dict[str, Any]:
            return analyze_financial_health(user_id)

        @tool("get_budget_recommendation")
        def _get_budget_recommendation(user_id: int = 1) -> Dict[str, Any]:
            return get_budget_recommendation(user_id)

        @tool("search_financial_context")
        def _search_financial_context(query: str, user_id: int = 1) -> Dict[str, Any]:
            return search_financial_context(query, user_id)

        return [
            _get_schema_info,
            _execute_sql,
            _analyze_financial_health,
            _get_budget_recommendation,
            _search_financial_context,
        ]
    except Exception:
        def _wrap(fn, name: str):
            def _inner(*args, **kwargs):
                return fn(*args, **kwargs)

            _inner.__name__ = name
            return _inner

        return [
            _wrap(get_schema_info, "get_schema_info"),
            _wrap(execute_sql, "execute_sql"),
            _wrap(analyze_financial_health, "analyze_financial_health"),
            _wrap(get_budget_recommendation, "get_budget_recommendation"),
            _wrap(search_financial_context, "search_financial_context"),
        ]


def _build_gemini_model() -> Any:
    """Create a Gemini chat model if an API key and client are available."""
    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return None

    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0.2,
        )
    except Exception as exc:
        LOG.warning("Gemini model unavailable, falling back to local agent: %s", exc)
        return None


def _build_langgraph_agent() -> Any:
    """Try to construct a LangGraph ReAct agent."""
    try:
        from langgraph.prebuilt import create_react_agent
    except Exception as exc:
        raise ImportError("langgraph is unavailable") from exc

    model = _build_gemini_model()
    if model is None:
        raise ImportError("Gemini model unavailable")

    tools = _build_tool_wrappers()
    try:
        return create_react_agent(model=model, tools=tools, prompt=FINANCIAL_SYSTEM_PROMPT)
    except TypeError:
        return create_react_agent(model=model, tools=tools, state_modifier=FINANCIAL_SYSTEM_PROMPT)


def create_agent() -> Any:
    """Factory: try to build a LangGraph ReAct agent, else return fallback."""
    try:
        return _build_langgraph_agent()
    except Exception as exc:
        LOG.info("Using fallback agent: %s", exc)
        return GraphRAGAgent()


try:
    from typing import TypedDict

    class AgentState(TypedDict, total=False):
        messages: List[Dict[str, Any]]
        user_id: int
        sql_query: Optional[str]
        query_results: Optional[Any]
        graph_context: Optional[Any]
        vector_context: Optional[Any]
        financial_analysis: Optional[Any]
        recommendations: Optional[Any]
        final_response: Optional[str]
except Exception:
    AgentState = dict


if __name__ == "__main__":
    agent = create_agent()
    state = {"messages": [{"role": "user", "content": "What was my biggest expense this month?"}], "user_id": 1}
    out = agent.invoke(state)
    print("FINAL RESPONSE:\n", out.get("final_response"))
