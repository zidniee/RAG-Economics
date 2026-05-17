# Financial context retriever
# Retrieves relevant financial context for queries

"""Hybrid retriever combining vector search and graph traversal."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .vector_store import FinancialVectorStore
from .graph_builder import FinancialGraphBuilder


class HybridRetriever:
    def __init__(self, vector_store: Optional[FinancialVectorStore] = None, graph: Optional[FinancialGraphBuilder] = None):
        self.vector_store = vector_store or FinancialVectorStore()
        self.graph_builder = graph or FinancialGraphBuilder()

    def retrieve(self, query: str, user_id: int, embedding: Optional[List[float]] = None, k: int = 5) -> Dict[str, Any]:
        """Retrieve hybrid context for a query and user.

        - vector_context: list of metadata from the vector store
        - graph_context: neighborhood around the user
        - combined: merged list (vector first, then graph nodes)
        """
        # vector part
        vector_results = []
        if embedding is not None:
            vector_results = self.vector_store.similarity_search(embedding, top_k=k)

        # graph part
        # ensure graph is built for the user
        _ = self.graph_builder.build_from_database(user_id)
        graph_context = self.graph_builder.traverse_from_user(user_id, depth=2)

        combined = {
            "vector_context": vector_results,
            "graph_context": graph_context,
            "combined": {"vector_count": len(vector_results), "graph_nodes": len(graph_context.get("nodes", []))},
        }
        return combined


__all__ = ["HybridRetriever"]

# def retrieve_transaction_context(query, transactions):
#     """Retrieve relevant transactions based on query"""
#     pass

# def retrieve_goal_context(user_id):
#     """Retrieve user's financial goals"""
#     pass

# def retrieve_budget_context(user_id):
#     """Retrieve budget information"""
#     pass

# def hybrid_retrieval(query, user_data):
#     """Perform hybrid vector + graph retrieval"""
#     pass
