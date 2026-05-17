"""database_tools.py

SQLite database utilities for the AI Financial Management Assistant.

Provides safe, parameterized access and helper analytics functions.

Functions:
- init_database()
- seed_sample_data()
- execute_query()
- get_database_info()
- add_transaction()
- get_transactions()
- get_monthly_expense()
- get_monthly_income()
- get_budget_status()
- get_financial_summary()
- search_transactions()
- get_top_expense_categories()
- get_cashflow_analysis()

This file is written to be non-destructive and safe to run in development.
"""
from __future__ import annotations

import json
import logging
import os
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, ValidationError

LOG = logging.getLogger(__name__)
DB_PATH = Path(os.environ.get("DATABASE_PATH", "database/finance.db"))
DB_PATH.parent.mkdir(exist_ok=True)


class TransactionModel(BaseModel):
	user_id: int
	type: str = Field(..., pattern=r"^(income|expense)$")
	category: str
	amount: float
	description: Optional[str] = None
	transaction_date: str  # YYYY-MM-DD


def _dict_factory(cursor: sqlite3.Cursor, row: sqlite3.Row) -> Dict[str, Any]:
	return {col[0]: row[idx] for idx, col in enumerate(cursor.description)}


def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
	path = db_path or DB_PATH
	conn = sqlite3.connect(str(path))
	conn.row_factory = _dict_factory
	return conn


def init_database(db_path: Optional[Path] = None) -> bool:
	"""Create database and required tables.

	Returns True on success.
	"""
	conn = _connect(db_path)
	try:
		cur = conn.cursor()
		cur.execute("PRAGMA journal_mode=WAL;")
		cur.executescript(
			"""
		PRAGMA foreign_keys = ON;

		CREATE TABLE IF NOT EXISTS users (
			user_id INTEGER PRIMARY KEY AUTOINCREMENT,
			full_name TEXT NOT NULL,
			email TEXT UNIQUE NOT NULL,
			created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
		);

		CREATE TABLE IF NOT EXISTS transactions (
			transaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
			user_id INTEGER NOT NULL,
			type TEXT CHECK(type IN ('income', 'expense')) NOT NULL,
			category TEXT NOT NULL,
			amount REAL NOT NULL,
			description TEXT,
			transaction_date DATE NOT NULL,
			created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
			FOREIGN KEY (user_id) REFERENCES users(user_id)
		);

		CREATE TABLE IF NOT EXISTS budgets (
			budget_id INTEGER PRIMARY KEY AUTOINCREMENT,
			user_id INTEGER NOT NULL,
			category TEXT NOT NULL,
			monthly_limit REAL NOT NULL,
			created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
			FOREIGN KEY (user_id) REFERENCES users(user_id),
			UNIQUE(user_id, category)
		);

		CREATE TABLE IF NOT EXISTS financial_goals (
			goal_id INTEGER PRIMARY KEY AUTOINCREMENT,
			user_id INTEGER NOT NULL,
			goal_name TEXT NOT NULL,
			target_amount REAL NOT NULL,
			current_amount REAL DEFAULT 0.0,
			deadline DATE,
			status TEXT DEFAULT 'active',
			created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
			FOREIGN KEY (user_id) REFERENCES users(user_id)
		);

		CREATE TABLE IF NOT EXISTS investments (
			investment_id INTEGER PRIMARY KEY AUTOINCREMENT,
			user_id INTEGER NOT NULL,
			investment_type TEXT NOT NULL,
			amount REAL NOT NULL,
			risk_level TEXT CHECK(risk_level IN ('low', 'medium', 'high')) NOT NULL,
			created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
			FOREIGN KEY (user_id) REFERENCES users(user_id)
		);

		CREATE INDEX IF NOT EXISTS idx_transactions_user_date ON transactions(user_id, transaction_date);
		CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);
		CREATE INDEX IF NOT EXISTS idx_budgets_user ON budgets(user_id);
		"""
		)
		conn.commit()
		return True
	except Exception as e:
		LOG.exception("init_database failed: %s", e)
		return False
	finally:
		conn.close()


def execute_query(sql: str, params: Tuple = (), db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
	"""Execute a safe parameterized SQL query and return rows as list of dicts.

	Note: For safety, this helper does not prevent DML statements; use responsibly.
	"""
	conn = _connect(db_path)
	try:
		cur = conn.cursor()
		cur.execute(sql, params)
		rows = cur.fetchall()
		return rows
	except Exception:
		LOG.exception("execute_query failed: %s -- %s", sql, params)
		raise
	finally:
		conn.close()


def get_database_info(db_path: Optional[Path] = None) -> str:
	"""Return a textual description of schema."""
	conn = _connect(db_path)
	try:
		cur = conn.cursor()
		cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table'")
		rows = cur.fetchall()
		parts = [f"-- {r['name']} --\n{r['sql']}" for r in rows]
		return "\n\n".join(parts)
	finally:
		conn.close()


def seed_sample_data(json_path: Optional[Path] = None, db_path: Optional[Path] = None) -> bool:
	"""Seed database from `data/sample_transactions.json`.

	Creates a default user if not present and inserts transactions.
	"""
	json_path = json_path or Path("data") / "sample_transactions.json"
	if not json_path.exists():
		LOG.warning("Sample data not found: %s", json_path)
		return False

	conn = _connect(db_path)
	try:
		with open(json_path, "r", encoding="utf-8") as f:
			data = json.load(f)

		cur = conn.cursor()
		# ensure at least one user exists (id 1)
		cur.execute("SELECT user_id FROM users LIMIT 1")
		row = cur.fetchone()
		if not row:
			cur.execute(
				"INSERT OR IGNORE INTO users (full_name, email) VALUES (?, ?)",
				("Demo User", "demo@example.com"),
			)
			conn.commit()

		# make seeding idempotent: if transactions already exist, skip re-insert
		cur.execute("SELECT COUNT(1) AS c FROM transactions")
		existing = cur.fetchone()
		if existing and int(existing.get("c", 0)) > 0:
			return True

		for t in data.get("transactions", []):
			try:
				# map keys from sample file to TransactionModel
				model = TransactionModel(
					user_id=t.get("user_id", 1),
					type=t["type"],
					category=t["category"],
					amount=float(t["amount"]),
					description=t.get("description"),
					transaction_date=t.get("date") or t.get("transaction_date"),
				)
			except ValidationError as ve:
				LOG.warning("Skipping invalid transaction: %s - %s", t, ve)
				continue

			cur.execute(
				"INSERT INTO transactions (user_id, type, category, amount, description, transaction_date) VALUES (?, ?, ?, ?, ?, ?)",
				(
					model.user_id,
					model.type,
					model.category,
					model.amount,
					model.description,
					model.transaction_date,
				),
			)
		conn.commit()
		return True
	except Exception:
		LOG.exception("seed_sample_data failed")
		return False
	finally:
		conn.close()


def add_transaction(
	user_id: int,
	type: str,
	category: str,
	amount: float,
	transaction_date: str,
	description: Optional[str] = None,
	db_path: Optional[Path] = None,
) -> int:
	"""Insert a transaction and return the new transaction_id."""
	try:
		model = TransactionModel(
			user_id=user_id,
			type=type,
			category=category,
			amount=amount,
			description=description,
			transaction_date=transaction_date,
		)
	except ValidationError as ve:
		LOG.error("Invalid transaction payload: %s", ve)
		raise

	conn = _connect(db_path)
	try:
		cur = conn.cursor()
		cur.execute(
			"INSERT INTO transactions (user_id, type, category, amount, description, transaction_date) VALUES (?, ?, ?, ?, ?, ?)",
			(model.user_id, model.type, model.category, model.amount, model.description, model.transaction_date),
		)
		conn.commit()
		return cur.lastrowid
	finally:
		conn.close()


def get_transactions(
	user_id: int,
	filters: Optional[Dict[str, Any]] = None,
	db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
	"""Retrieve transactions for a user with optional filters.

	Supported filters: start_date, end_date, type, category, limit, offset
	"""
	filters = filters or {}
	sql = "SELECT * FROM transactions WHERE user_id = ?"
	params: List[Any] = [user_id]

	if filters.get("type"):
		sql += " AND type = ?"
		params.append(filters["type"])
	if filters.get("category"):
		sql += " AND category = ?"
		params.append(filters["category"])
	if filters.get("start_date"):
		sql += " AND transaction_date >= ?"
		params.append(filters["start_date"])
	if filters.get("end_date"):
		sql += " AND transaction_date <= ?"
		params.append(filters["end_date"])
	sql += " ORDER BY transaction_date DESC"
	if filters.get("limit"):
		sql += " LIMIT ?"
		params.append(int(filters["limit"]))
	if filters.get("offset"):
		sql += " OFFSET ?"
		params.append(int(filters["offset"]))

	return execute_query(sql, tuple(params), db_path)


def get_monthly_expense(user_id: int, month: str, db_path: Optional[Path] = None) -> float:
	"""Return sum of expenses for given month (YYYY-MM)."""
	sql = "SELECT IFNULL(SUM(amount),0) as total FROM transactions WHERE user_id = ? AND type = 'expense' AND strftime('%Y-%m', transaction_date) = ?"
	rows = execute_query(sql, (user_id, month), db_path)
	return float(rows[0]["total"]) if rows else 0.0


def get_monthly_income(user_id: int, month: str, db_path: Optional[Path] = None) -> float:
	"""Return sum of income for given month (YYYY-MM)."""
	sql = "SELECT IFNULL(SUM(amount),0) as total FROM transactions WHERE user_id = ? AND type = 'income' AND strftime('%Y-%m', transaction_date) = ?"
	rows = execute_query(sql, (user_id, month), db_path)
	return float(rows[0]["total"]) if rows else 0.0


def get_budget_status(user_id: int, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
	"""Return budget vs spent for each budget category for current month."""
	sql = (
		"SELECT b.category, b.monthly_limit, IFNULL(SUM(t.amount),0) as spent "
		"FROM budgets b LEFT JOIN transactions t ON b.user_id = t.user_id AND b.category = t.category AND strftime('%Y-%m', t.transaction_date) = strftime('%Y-%m', 'now') "
		"WHERE b.user_id = ? GROUP BY b.budget_id"
	)
	return execute_query(sql, (user_id,), db_path)


def get_top_expense_categories(user_id: int, limit: int = 5, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
	sql = (
		"SELECT category, SUM(amount) as total_spent FROM transactions "
		"WHERE user_id = ? AND type = 'expense' GROUP BY category ORDER BY total_spent DESC LIMIT ?"
	)
	return execute_query(sql, (user_id, limit), db_path)


def search_transactions(user_id: int, keyword: str, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
	like = f"%{keyword}%"
	sql = "SELECT * FROM transactions WHERE user_id = ? AND (description LIKE ? OR category LIKE ?) ORDER BY transaction_date DESC"
	return execute_query(sql, (user_id, like, like), db_path)


def get_cashflow_analysis(user_id: int, months: int = 6, db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
	"""Return list of months with income and expense totals for the last `months` months."""
	sql = (
		"SELECT strftime('%Y-%m', transaction_date) as month, "
		"SUM(CASE WHEN type='income' THEN amount ELSE 0 END) as income, "
		"SUM(CASE WHEN type='expense' THEN amount ELSE 0 END) as expense "
		"FROM transactions WHERE user_id = ? "
		"AND transaction_date >= date('now', '-' || ? || ' months') "
		"GROUP BY month ORDER BY month DESC LIMIT ?"
	)
	return execute_query(sql, (user_id, months - 1, months), db_path)


def get_financial_summary(user_id: int, db_path: Optional[Path] = None) -> Dict[str, Any]:
	"""Return a compact financial summary for user."""
	cur_month = sqlite3.connect(":memory:")  # small util to compute current month
	try:
		# compute current month string
		cur = cur_month.cursor()
		cur.execute("SELECT strftime('%Y-%m', 'now') as m")
		month = cur.fetchone()[0]
	finally:
		cur_month.close()

	total_income = get_monthly_income(user_id, month, db_path)
	total_expense = get_monthly_expense(user_id, month, db_path)
	top_cats = get_top_expense_categories(user_id, 5, db_path)
	budgets = get_budget_status(user_id, db_path)
	cashflow = get_cashflow_analysis(user_id, 6, db_path)

	return {
		"month": month,
		"monthly_income": total_income,
		"monthly_expense": total_expense,
		"top_expense_categories": top_cats,
		"budgets": budgets,
		"cashflow_last_6_months": cashflow,
	}


if __name__ == "__main__":
	logging.basicConfig(level=logging.INFO)
	ok = init_database()
	print("init_database:", ok)
