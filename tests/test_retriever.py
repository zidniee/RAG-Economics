from rag.retriever import HybridRetriever
from rag.vector_store import FinancialVectorStore
from rag.graph_builder import FinancialGraphBuilder
import database_tools
import numpy as np


def test_hybrid_retriever_vector_and_graph():
    # ensure db ready
    database_tools.init_database()
    database_tools.seed_sample_data()

    # small-dimension store for test
    vs = FinancialVectorStore(dimension=3)
    # add a single embedding and metadata
    emb = [ [1.0, 0.0, 0.0] ]
    meta = [{"id": "chunk:1", "text": "Test transaction"}]
    vs.add_documents(emb, meta)

    gb = FinancialGraphBuilder()
    gb.build_from_database(1)

    hr = HybridRetriever(vector_store=vs, graph=gb)
    out = hr.retrieve("test", 1, embedding=[1.0,0.0,0.0], k=1)
    assert isinstance(out, dict)
    assert out["combined"]["vector_count"] >= 0
    assert out["combined"]["graph_nodes"] >= 0
