import os
from pathlib import Path

import database_tools


def test_init_and_seed():
    # ensure DB initialized and sample data seeded
    assert database_tools.init_database() is True
    assert database_tools.seed_sample_data() is True

    txs = database_tools.get_transactions(1, {"limit": 10})
    assert isinstance(txs, list)


def test_add_transaction_and_top_categories():
    tx_id = database_tools.add_transaction(
        user_id=1, type="expense", category="TestCat", amount=123.0, transaction_date="2024-05-01", description="pytest"
    )
    assert tx_id > 0
    top = database_tools.get_top_expense_categories(1, limit=10)
    assert isinstance(top, list)


def test_parameterized_search_safety():
    res = database_tools.search_transactions(1, "'; DROP TABLE users; --")
    assert isinstance(res, list)
