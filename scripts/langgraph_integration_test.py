"""Simple integration test for LangGraph + Gemini wiring.

Tries to create the agent and run a sample query. Useful for CI.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is importable when this script is executed directly.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graph_rag import create_agent


def run_test():
    logging.basicConfig(level=logging.INFO)
    agent = create_agent()
    state = {"messages": [{"role": "user", "content": "Apa kategori pengeluaran terbesar saya bulan ini?"}], "user_id": 1}
    out = agent.invoke(state)
    print("FINAL RESPONSE:\n", out.get("final_response"))


if __name__ == "__main__":
    run_test()
