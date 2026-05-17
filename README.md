# AI GraphRAG Financial Management Assistant

A Streamlit-based personal finance assistant that combines SQLite analytics, GraphRAG retrieval, and a LangGraph-style agent workflow with a safe fallback when optional AI dependencies are unavailable.

## Features

- Track income and expenses in SQLite
- Hybrid retrieval with graph + vector context
- Safe SQL tools with schema-first execution
- Budget and cashflow insights
- Streamlit UI with charts and SQL visualization
- Optional Google Gemini + LangGraph integration

## Quickstart

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Initialize the database and seed sample data:

```bash
python -c "import database_tools; database_tools.init_database(); database_tools.seed_sample_data()"
```

Populate the vector store:

```bash
python scripts/populate_vectors.py --user 1
```

Run the app:

```bash
streamlit run app.py
```

Run the smoke test:

```bash
python app.py
```

Run the tests:

```bash
pytest -q
```

## Environment Variables

- `GOOGLE_API_KEY`: Google Gemini API key for LangGraph integration
- `GEMINI_API_KEY`: alternate key name supported by the agent factory
- `FORCE_FALLBACK_EMBEDDINGS`: set to `1` in CI to avoid model downloads

## Project Layout

- `app.py`: Streamlit UI and smoke test runner
- `database_tools.py`: SQLite setup, CRUD, and analytics helpers
- `graph_rag.py`: agent orchestration and LangGraph integration
- `orchestrator.py`: explicit data-flow pipeline used
- `rag/`: chunking, graph builder, retriever, and vector store
- `scripts/`: vector population and integration smoke tests
- `docs/`: architecture, dev, and deploy notes

## Notes

- The app prefers a real LangGraph + Gemini path when the dependencies and API key are available.
- If optional dependencies are missing, it falls back to a deterministic local agent so the project remains runnable.
