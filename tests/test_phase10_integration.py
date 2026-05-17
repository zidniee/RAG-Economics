from graph_rag import create_agent
from orchestrator import process_user_query


def test_process_user_query_smoke():
    out = process_user_query(1, "Apa kategori pengeluaran terbesar saya bulan ini?")
    assert isinstance(out, dict)
    assert out.get("final_response")
    assert isinstance(out.get("tool_calls"), list)
    assert out.get("sql_query") is not None


def test_agent_factory_smoke():
    agent = create_agent()
    state = {"messages": [{"role": "user", "content": "Berapa pengeluaran terbesar saya bulan ini?"}], "user_id": 1}
    out = agent.invoke(state)
    assert isinstance(out, dict)
    assert out.get("final_response")
    assert isinstance(out.get("tool_calls"), list)
