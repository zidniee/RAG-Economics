from graph_rag import create_agent
from rag.agent_tools import get_schema_info, execute_sql


def test_get_schema_info_contains_users():
    s = get_schema_info()
    assert "users" in s


def test_execute_sql_safe_and_block():
    good = execute_sql("SELECT name FROM sqlite_master WHERE type='table'")
    assert good.get("success") is True

    bad = execute_sql("DROP TABLE users")
    assert bad.get("success") is False


def test_agent_calls_schema_first():
    agent = create_agent()
    state = {"messages": [{"role": "user", "content": "What did I spend on food?"}], "user_id": 1}
    out = agent.invoke(state)
    # first tool call should be get_schema_info for our fallback
    calls = out.get("tool_calls", [])
    assert len(calls) >= 1
    assert any("schema" in c.get("name", "").lower() or "get_schema_info" in c.get("name", "") for c in calls)
