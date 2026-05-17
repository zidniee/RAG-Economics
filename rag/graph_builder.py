"""Graph builder for Financial GraphRAG.

Builds an in-memory NetworkX graph from database rows. Nodes:
- USER, TRANSACTION, CATEGORY, GOAL, BUDGET, INVESTMENT
Edges follow relationships described in the plan.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import networkx as nx

import database_tools


class FinancialGraphBuilder:
    def __init__(self):
        self.graph = nx.DiGraph()

    def _add_user(self, user: Dict[str, Any]):
        uid = f"user:{user['user_id']}"
        self.graph.add_node(uid, label="USER", **user)

    def _add_transaction(self, tx: Dict[str, Any]):
        tid = f"tx:{tx['transaction_id']}"
        self.graph.add_node(tid, label="TRANSACTION", **tx)
        # link to user
        uid = f"user:{tx['user_id']}"
        if self.graph.has_node(uid):
            self.graph.add_edge(uid, tid, type="USER_HAS_TRANSACTION", created_at=tx.get("created_at"))
        # category node
        cat = f"cat:{tx.get('category')}"
        if not self.graph.has_node(cat):
            self.graph.add_node(cat, label="CATEGORY", name=tx.get('category'))
        self.graph.add_edge(tid, cat, type="TRANSACTION_IN_CATEGORY", amount=tx.get('amount'))

    def _add_budget(self, b: Dict[str, Any]):
        bid = f"budget:{b['budget_id']}"
        self.graph.add_node(bid, label="BUDGET", **b)
        uid = f"user:{b['user_id']}"
        self.graph.add_edge(uid, bid, type="USER_HAS_BUDGET")
        # link budget <-> category
        cat = f"cat:{b.get('category')}"
        if not self.graph.has_node(cat):
            self.graph.add_node(cat, label="CATEGORY", name=b.get('category'))
        self.graph.add_edge(cat, bid, type="CATEGORY_HAS_BUDGET")

    def _add_goal(self, g: Dict[str, Any]):
        gid = f"goal:{g['goal_id']}"
        self.graph.add_node(gid, label="GOAL", **g)
        uid = f"user:{g['user_id']}"
        self.graph.add_edge(uid, gid, type="USER_HAS_GOAL")

    def _add_investment(self, inv: Dict[str, Any]):
        iid = f"inv:{inv['investment_id']}"
        self.graph.add_node(iid, label="INVESTMENT", **inv)
        uid = f"user:{inv['user_id']}"
        self.graph.add_edge(uid, iid, type="USER_HAS_INVESTMENT")

    def build_from_database(self, user_id: int, db_path: Optional[str] = None) -> nx.DiGraph:
        """Build graph for a given user id by querying the database.

        Returns the NetworkX DiGraph instance.
        """
        # clear existing graph
        self.graph = nx.DiGraph()

        # fetch user
        conn_user = database_tools.execute_query("SELECT * FROM users WHERE user_id = ?", (user_id,), db_path)
        if not conn_user:
            return self.graph
        user = conn_user[0]
        self._add_user(user)

        # transactions
        txs = database_tools.execute_query("SELECT * FROM transactions WHERE user_id = ?", (user_id,), db_path)
        for tx in txs:
            self._add_transaction(tx)

        # budgets
        budgets = database_tools.execute_query("SELECT * FROM budgets WHERE user_id = ?", (user_id,), db_path)
        for b in budgets:
            self._add_budget(b)

        # goals
        goals = database_tools.execute_query("SELECT * FROM financial_goals WHERE user_id = ?", (user_id,), db_path)
        for g in goals:
            self._add_goal(g)

        # investments
        invs = database_tools.execute_query("SELECT * FROM investments WHERE user_id = ?", (user_id,), db_path)
        for inv in invs:
            self._add_investment(inv)

        # computed edges: CATEGORY_EXCEEDS_BUDGET
        for cat_node, data in list(self.graph.nodes(data=True)):
            if isinstance(cat_node, str) and cat_node.startswith("cat:"):
                cat_name = data.get("name")
                # find budget node for this category
                for b_node, bdata in list(self.graph.nodes(data=True)):
                    if b_node.startswith("budget:") and bdata.get("category") == cat_name:
                        # compute spent
                        spent = 0.0
                        for pred in self.graph.predecessors(cat_node):
                            # predecessor may be tx id
                            if pred.startswith("tx:"):
                                spent += float(self.graph.nodes[pred].get("amount") or 0)
                        limit = float(bdata.get("monthly_limit") or 0)
                        if spent > limit:
                            self.graph.add_edge(cat_node, b_node, type="CATEGORY_EXCEEDS_BUDGET", overspend_amount=spent - limit)

        return self.graph

    def traverse_from_user(self, user_id: int, depth: int = 2) -> Dict[str, Any]:
        """Traverse graph neighborhood from user node up to `depth` and return a serializable context."""
        uid = f"user:{user_id}"
        if not self.graph.has_node(uid):
            return {"nodes": [], "edges": []}

        nodes = set([uid])
        frontier = {uid}
        for _ in range(depth):
            next_frontier = set()
            for n in frontier:
                next_frontier.update(self.graph.successors(n))
                next_frontier.update(self.graph.predecessors(n))
            next_frontier -= nodes
            if not next_frontier:
                break
            nodes.update(next_frontier)
            frontier = next_frontier

        node_list = []
        for n in nodes:
            node_list.append({"id": n, "data": dict(self.graph.nodes[n])})

        edge_list = []
        for a, b, data in self.graph.subgraph(nodes).edges(data=True):
            edge_list.append({"source": a, "target": b, "data": dict(data)})

        return {"nodes": node_list, "edges": edge_list}


    def get_graph_metrics(self) -> Dict[str, Any]:
        return {"nodes": self.graph.number_of_nodes(), "edges": self.graph.number_of_edges()}


__all__ = ["FinancialGraphBuilder"]
