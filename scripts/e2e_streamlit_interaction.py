"""End-to-end Streamlit interaction test using streamlit.testing.

This verifies:
1) app loads
2) Initialize Database button can be clicked
3) chat input sends a question
4) assistant response is rendered
"""
from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run_e2e() -> dict:
    at = AppTest.from_file("app.py")
    at.run(timeout=60)

    # Initialize DB via sidebar button if present.
    for btn in at.button:
        if (btn.label or "").strip().lower() == "initialize database":
            btn.click()
            at.run(timeout=60)
            break

    # Send a chat prompt.
    if len(at.chat_input) == 0:
        raise RuntimeError("chat_input component not found")
    at.chat_input[0].set_value("Berapa pengeluaran terbesar saya bulan ini?")
    at.run(timeout=60)

    # Validate assistant responded in rendered markdown/text blocks.
    rendered_text = "\n".join([str(x.value) for x in at.markdown])
    assistant_text_found = (
        "financial health" in rendered_text.lower()
        or "top expense" in rendered_text.lower()
        or "recommendations" in rendered_text.lower()
        or "schema" in rendered_text.lower()
    )

    if not assistant_text_found:
        raise AssertionError("Assistant response not detected in rendered UI")

    return {
        "status": "ok",
        "chat_messages": len(at.chat_message),
        "markdown_blocks": len(at.markdown),
    }


if __name__ == "__main__":
    result = run_e2e()
    print(result)
