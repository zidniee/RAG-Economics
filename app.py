"""Streamlit app entrypoint and a non-interactive smoke-test runner.

This file provides a Streamlit UI when launched with `streamlit run app.py`.
It also exposes a `smoke_test()` which is executed when running `python app.py`
to validate backend integrations in CI or local dev.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

import database_tools
from financial_analyzer import (
    analyze_expenses,
    calculate_financial_health_score,
    get_budget_recommendation,
    analyze_goal_feasibility,
)
from graph_rag import create_agent

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)

LOG_DIR = Path("logs")
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "app.log"
if not any(isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == str(LOG_FILE.resolve()) for h in LOG.handlers):
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.addHandler(handler)
LOG.propagate = False


def _format_currency(value: float, currency: str) -> str:
    if currency.upper() == "IDR":
        return f"Rp {value:,.0f}"
    return f"{currency} {value:,.2f}"


def _distinct_categories(user_id: int = 1) -> List[str]:
    txs = database_tools.get_transactions(user_id, {"limit": 1000})
    categories = sorted({str(t.get("category")) for t in txs if t.get("category")})
    return categories


def init_system() -> Any:
    """Initialize DB (if needed) and create agent."""
    ok = database_tools.init_database()
    if ok:
        database_tools.seed_sample_data()
    return create_agent()


def smoke_test() -> None:
    """Run a non-interactive smoke test to validate integrations."""
    print("Running smoke tests...")
    ok = database_tools.init_database()
    print("init_database:", ok)
    seeded = database_tools.seed_sample_data()
    print("seed_sample_data:", seeded)

    summary = database_tools.get_financial_summary(1)
    print("financial_summary:", summary)

    agent = create_agent()
    state = {"messages": [{"role": "user", "content": "Berapa pengeluaran terbesar saya bulan ini?"}], "user_id": 1}
    start = time.time()
    out = agent.invoke(state)
    elapsed = time.time() - start
    LOG.info("agent.invoke elapsed=%.3fs", elapsed)
    print("Agent final_response (snippet):", out.get("final_response", "")[:300])

    txs = database_tools.get_transactions(1, {"limit": 50})
    ae = analyze_expenses(txs)
    print("analyze_expenses top categories:", ae.get("top_categories"))
    health = calculate_financial_health_score({"income": summary.get("monthly_income", 0), "expense": summary.get("monthly_expense", 0)})
    print("health score:", health)


def run_streamlit() -> None:
    import streamlit as st
    import plotly.express as px

    st.set_page_config(page_title="AI Financial Assistant", page_icon="💸", layout="wide")

    if "agent" not in st.session_state:
        st.session_state.agent = None
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "db_initialized" not in st.session_state:
        st.session_state.db_initialized = False
    if "timeframe_months" not in st.session_state:
        st.session_state.timeframe_months = 6
    if "currency" not in st.session_state:
        st.session_state.currency = "IDR"
    if "selected_categories" not in st.session_state:
        st.session_state.selected_categories = []

    @st.cache_data(show_spinner=False, ttl=60)
    def cached_summary(user_id: int) -> Dict[str, Any]:
        return database_tools.get_financial_summary(user_id)

    @st.cache_data(show_spinner=False, ttl=60)
    def cached_cashflow(user_id: int, months: int) -> List[Dict[str, Any]]:
        return database_tools.get_cashflow_analysis(user_id, months=months)

    @st.cache_data(show_spinner=False, ttl=60)
    def cached_top_categories(user_id: int) -> List[Dict[str, Any]]:
        return database_tools.get_top_expense_categories(user_id, limit=8)

    with st.sidebar:
        st.header("Settings")
        api_key = st.text_input("Google API Key", type="password", key="api_key")
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
            st.session_state.google_api_key = api_key
            st.success("Google API Key set for this session")

        if st.button("Initialize Database", use_container_width=True):
            ok = database_tools.init_database()
            seeded = database_tools.seed_sample_data()
            st.session_state.db_initialized = ok and seeded
            if st.session_state.db_initialized:
                st.success("Database initialized and sample data seeded.")

        if st.button("Reset Conversation", use_container_width=True):
            st.session_state.messages = []
            st.success("Conversation reset.")

        st.markdown("---")
        st.subheader("User Settings")
        st.session_state.timeframe_months = st.slider("Analytics window (months)", 1, 12, st.session_state.timeframe_months)
        st.session_state.currency = st.selectbox("Currency", ["IDR", "USD"], index=0 if st.session_state.currency == "IDR" else 1)
        all_categories = _distinct_categories(1)
        st.session_state.selected_categories = st.multiselect("Filter categories", options=all_categories, default=st.session_state.selected_categories)

        st.markdown("---")
        st.subheader("Financial Summary")
        if st.session_state.db_initialized:
            summary = cached_summary(1)
            st.metric("Month", summary.get("month"))
            st.metric("Monthly Income", _format_currency(float(summary.get("monthly_income", 0) or 0), st.session_state.currency))
            st.metric("Monthly Expense", _format_currency(float(summary.get("monthly_expense", 0) or 0), st.session_state.currency))
        else:
            st.info("Initialize the database to view summary.")

        st.markdown("---")
        st.subheader("Budget Overview")
        if st.session_state.db_initialized:
            budgets = database_tools.get_budget_status(1)
            if budgets:
                for b in budgets:
                    limit = float(b.get("monthly_limit") or 0)
                    spent = float(b.get("spent") or 0)
                    pct = (spent / limit) if limit > 0 else 0
                    st.write(f"{b.get('category')}: {_format_currency(spent, st.session_state.currency)} / {_format_currency(limit, st.session_state.currency)}")
                    st.progress(min(1.0, pct))
            else:
                st.info("No budgets defined.")

    st.title("AI Financial Assistant")
    st.caption("GraphRAG + SQLite + LangGraph/Gemini with a safe fallback agent")

    if st.session_state.agent is None:
        st.session_state.agent = init_system()
        st.session_state.db_initialized = True

    cols = st.columns([3, 1])
    with cols[0]:
        st.subheader("Chat")

        for msg in st.session_state.messages:
            role = msg.get("role")
            content = msg.get("content")
            if role == "user":
                st.chat_message("user").write(content)
            else:
                with st.chat_message("assistant"):
                    st.write(content)
                    if msg.get("sql"):
                        with st.expander("SQL Query"):
                            st.code(msg.get("sql"), language="sql")
                    if msg.get("query_results"):
                        with st.expander("SQL Results"):
                            st.dataframe(pd.DataFrame(msg.get("query_results")))
                    if msg.get("recommendations"):
                        with st.expander("Recommendations"):
                            st.json(msg.get("recommendations"))

        prompt = st.chat_input("Ask about your finances...")
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            state = {"messages": st.session_state.messages, "user_id": 1}
            try:
                LOG.info("Invoking agent for prompt: %s", prompt)
                start = time.time()
                resp = st.session_state.agent.invoke(state)
                elapsed = time.time() - start
                LOG.info("Agent invoked (%.3fs) — sql=%s", elapsed, resp.get("sql_query"))

                final = resp.get("final_response") or "I couldn't generate a response."
                if len(final) > 200:
                    parts = [p.strip() for p in final.split(".") if p.strip()]
                else:
                    parts = [final]

                with st.chat_message("assistant"):
                    placeholder = st.empty()
                    acc = ""
                    for p in parts:
                        acc += (p + ("." if not p.endswith(".") else "")) + " "
                        placeholder.write(acc)
                        time.sleep(0.05)
                    if resp.get("sql_query"):
                        with st.expander("SQL Query"):
                            st.code(resp.get("sql_query"), language="sql")
                    if resp.get("query_results"):
                        with st.expander("SQL Results"):
                            st.dataframe(pd.DataFrame(resp.get("query_results")))
                    if resp.get("recommendations"):
                        with st.expander("Recommendations"):
                            st.json(resp.get("recommendations"))

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": final,
                        "sql": resp.get("sql_query"),
                        "query_results": resp.get("query_results", {}).get("rows") if isinstance(resp.get("query_results"), dict) else resp.get("query_results"),
                        "recommendations": resp.get("recommendations"),
                    }
                )
            except Exception as e:
                LOG.exception("Agent invoke failed: %s", e)
                st.session_state.messages.append({"role": "assistant", "content": f"Error: {e}"})

    with cols[1]:
        st.subheader("Insights & Charts")
        with st.expander("Diagnostics / Logs"):
            try:
                if LOG_FILE.exists():
                    with open(LOG_FILE, "r", encoding="utf-8") as lf:
                        lines = lf.readlines()[-200:]
                    st.code("".join(lines[-100:]))
                else:
                    st.write("No logs available yet.")
            except Exception:
                st.write("No logs available yet.")

        if st.session_state.db_initialized:
            summary = cached_summary(1)
            top = cached_top_categories(1)
            if st.session_state.selected_categories:
                top = [row for row in top if row.get("category") in st.session_state.selected_categories]
            if top:
                labels = [t.get("category") for t in top]
                values = [t.get("total_spent") for t in top]
                fig = px.pie(names=labels, values=values, title="Top Expense Categories")
                st.plotly_chart(fig, use_container_width=True)

            cashflow = cached_cashflow(1, st.session_state.timeframe_months)
            if cashflow:
                df = pd.DataFrame(list(reversed(cashflow)))
                if not df.empty:
                    st.plotly_chart(
                        px.bar(df, x="month", y=["income", "expense"], title="Income vs Expense"),
                        use_container_width=True,
                    )
                    st.plotly_chart(
                        px.line(df, x="month", y=["income", "expense"], markers=True, title="Monthly Trend"),
                        use_container_width=True,
                    )
        else:
            st.info("Initialize DB to view insights.")


def _is_running_in_streamlit() -> bool:
    # Primary check: active script run context.
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return True
    except Exception:
        pass

    # Fallback checks for environments where run context isn't available yet.
    if os.environ.get("STREAMLIT_SERVER_PORT"):
        return True

    if any(name.startswith("streamlit.runtime") for name in sys.modules):
        return True

    if any("streamlit" in arg.lower() for arg in sys.argv):
        return True

    return False


if _is_running_in_streamlit():
    run_streamlit()
elif __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    smoke_test()
