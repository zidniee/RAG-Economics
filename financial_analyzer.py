"""Financial analysis module

Provides core analysis functions used by the agent and UI:
- spending pattern detection
- budget health scoring
- cashflow analysis and forecasting
- goal feasibility helpers

These functions are implemented to be small, well-typed, and testable.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional
from collections import defaultdict, Counter
from datetime import datetime
import statistics
import math

import numpy as np


def _parse_date(d: str) -> datetime:
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y/%m/%d", "%Y/%m"):
        try:
            return datetime.strptime(d, fmt)
        except Exception:
            continue
    # fallback
    return datetime.fromisoformat(d)


def analyze_expenses(transactions: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Detect spending patterns from a list of transactions.

    transactions: list of dict with keys: amount, category, transaction_date (or date), description
    Returns summary including category totals, weekday/weekend split, recurring candidates,
    monthly trend and category velocity.
    """
    if not transactions:
        return {}

    # Normalize
    txs = []
    for t in transactions:
        try:
            amt = float(t.get("amount") or t.get("value") or 0)
            cat = t.get("category") or "uncategorized"
            date_s = t.get("transaction_date") or t.get("date") or t.get("created_at")
            dt = _parse_date(date_s) if date_s else None
            desc = t.get("description", "")
            txs.append({"amount": amt, "category": cat, "date": dt, "description": desc})
        except Exception:
            continue

    # Category totals
    cat_totals = defaultdict(float)
    monthly_buckets = defaultdict(float)
    weekday = defaultdict(float)
    for tx in txs:
        if tx["amount"] <= 0:
            continue
        cat_totals[tx["category"]] += tx["amount"]
        if tx["date"]:
            key = tx["date"].strftime("%Y-%m")
            monthly_buckets[key] += tx["amount"]
            wd = tx["date"].weekday()
            weekday["weekend" if wd >= 5 else "weekday"] += tx["amount"]

    # Recurring detection: same description/category with similar amounts across months
    recurring = []
    signature = defaultdict(list)
    for tx in txs:
        if tx["date"]:
            sig = (tx["category"].lower(), tx["description"].lower())
            signature[sig].append((tx["date"].strftime("%Y-%m"), tx["amount"]))

    for sig, occurrences in signature.items():
        months = set(m for m, _ in occurrences)
        amounts = [a for _, a in occurrences]
        if len(months) >= 2 and (statistics.pstdev(amounts) <= (statistics.mean(amounts) * 0.2)):
            recurring.append({"category": sig[0], "description": sig[1], "count": len(occurrences), "avg_amount": round(statistics.mean(amounts), 2)})

    # Category velocity: compare last two months if available
    months_sorted = sorted(monthly_buckets.items())
    velocity = {}
    if len(months_sorted) >= 2:
        prev = months_sorted[-2][1]
        last = months_sorted[-1][1]
        velocity["month_over_month_pct"] = round(((last - prev) / prev * 100) if prev > 0 else 0.0, 2)
    else:
        velocity["month_over_month_pct"] = 0.0

    top_categories = sorted([{"category": k, "amount": v} for k, v in cat_totals.items()], key=lambda x: x["amount"], reverse=True)

    return {
        "top_categories": top_categories[:10],
        "monthly_totals": dict(monthly_buckets),
        "weekday_vs_weekend": dict(weekday),
        "recurring_candidates": recurring,
        "velocity": velocity,
    }


def calculate_financial_health_score(user_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a health score from a user summary.

    Expected keys in user_data: income (monthly), expense (monthly), emergency_fund (optional), debts (optional)
    Returns a dict with `score` (0-100) and contributing metrics.
    """
    income = float(user_data.get("income", 0.0) or 0.0)
    expense = float(user_data.get("expense", 0.0) or 0.0)
    savings = max(income - expense, 0.0)
    savings_rate = (savings / income * 100) if income > 0 else 0.0

    # Emergency fund factor
    ef = float(user_data.get("emergency_fund", 0.0) or 0.0)
    ef_months = (ef / expense) if expense > 0 else 0.0

    # Debt factor
    debts = float(user_data.get("debts", 0.0) or 0.0)
    debt_ratio = (debts / income) if income > 0 else math.inf

    score = 50
    # savings rate influence
    if savings_rate >= 20:
        score += 30
    elif savings_rate >= 10:
        score += 15
    elif savings_rate > 0:
        score += 5

    # emergency fund
    if ef_months >= 6:
        score += 10
    elif ef_months >= 3:
        score += 5

    # debt penalty
    if debt_ratio == math.inf:
        score -= 10
    elif debt_ratio > 1:
        score -= 15
    elif debt_ratio > 0.5:
        score -= 5

    score = max(0, min(100, int(score)))

    return {
        "income": income,
        "expense": expense,
        "savings_rate": round(savings_rate, 2),
        "emergency_fund_months": round(ef_months, 2),
        "debt_ratio": round(debt_ratio if debt_ratio != math.inf else -1, 2),
        "score": score,
    }


def get_budget_recommendation(transactions: List[Dict[str, Any]], income: float) -> Dict[str, Any]:
    """Generate simple budget recommendations given transactions and monthly income.

    Uses percent-of-income heuristics and highlights overspent categories.
    """
    if income <= 0:
        return {"error": "Invalid income"}

    cat_totals = defaultdict(float)
    for t in transactions:
        if t.get("amount") and t.get("category"):
            if float(t.get("amount")) > 0:
                cat_totals[t.get("category")] += float(t.get("amount"))

    # Simple guideline (flexible): housing 30%, food 10%, transport 10%, savings 20%, others rest
    guidelines = {"Housing": 0.3, "Food": 0.1, "Transportation": 0.1, "Savings": 0.2}

    recs = []
    for cat, amt in sorted(cat_totals.items(), key=lambda x: x[1], reverse=True):
        pct = amt / income
        recommended_pct = guidelines.get(cat, 0.05)
        if pct > recommended_pct:
            recs.append({"category": cat, "spent": amt, "pct_of_income": round(pct * 100, 2), "advice": f"Reduce to ~{int(recommended_pct*100)}% of income"})
        else:
            recs.append({"category": cat, "spent": amt, "pct_of_income": round(pct * 100, 2), "advice": "Within guideline"})

    return {"income": income, "recommendations": recs}


def detect_spending_anomalies(transactions: List[Dict[str, Any]], z_thresh: float = 2.5) -> Dict[str, Any]:
    """Detect outliers in transaction amounts (global and per-category) using z-score."""
    amounts = [float(t.get("amount", 0)) for t in transactions if float(t.get("amount", 0)) > 0]
    anomalies = []
    if not amounts:
        return {"anomalies": anomalies}

    mean = statistics.mean(amounts)
    stdev = statistics.pstdev(amounts) if len(amounts) > 1 else 0

    for t in transactions:
        a = float(t.get("amount", 0))
        if stdev > 0 and abs((a - mean) / stdev) >= z_thresh:
            anomalies.append(t)

    # per-category anomalies using median absolute deviation
    per_cat = {}
    cats = defaultdict(list)
    for t in transactions:
        if t.get("category") and float(t.get("amount", 0)) > 0:
            cats[t.get("category")].append(float(t.get("amount")))

    for cat, vals in cats.items():
        med = statistics.median(vals)
        mad = statistics.median([abs(v - med) for v in vals]) if vals else 0
        outliers = []
        if mad > 0:
            for t in transactions:
                if t.get("category") == cat:
                    if abs(t.get("amount") - med) / mad > 3:
                        outliers.append(t)
        if outliers:
            per_cat[cat] = outliers

    return {"global_anomalies": anomalies, "per_category_anomalies": per_cat}


def forecast_expenses(historical_transactions: List[Dict[str, Any]], months_ahead: int = 3) -> Dict[str, Any]:
    """Forecast total monthly expenses for the next `months_ahead` months using linear trend on monthly totals.

    Returns predicted totals keyed by YYYY-MM string.
    """
    monthly = defaultdict(float)
    for t in historical_transactions:
        date_s = t.get("transaction_date") or t.get("date")
        if not date_s:
            continue
        try:
            dt = _parse_date(date_s)
        except Exception:
            continue
        key = dt.strftime("%Y-%m")
        if float(t.get("amount", 0)) > 0:
            monthly[key] += float(t.get("amount"))

    months = sorted(monthly.items())
    if len(months) < 2:
        return {"error": "Not enough history to forecast"}

    # numeric x (0..n-1) and y values
    x = np.arange(len(months))
    y = np.array([v for _, v in months], dtype=float)
    # fit linear model
    coeffs = np.polyfit(x, y, 1)
    slope, intercept = coeffs[0], coeffs[1]

    preds = {}
    last_dt = datetime.strptime(months[-1][0] + "-01", "%Y-%m-%d")
    for i in range(1, months_ahead + 1):
        xi = len(months) - 1 + i
        val = slope * xi + intercept
        # month increment
        month_dt = (last_dt.replace(day=1) + np.timedelta64(i, 'M')) if hasattr(np, 'timedelta64') else None
        # fallback: simple month increment using arithmetic
        ym = (last_dt.month - 1 + i) % 12 + 1
        yy = last_dt.year + ((last_dt.month - 1 + i) // 12)
        key = f"{yy:04d}-{ym:02d}"
        preds[key] = max(0.0, float(val))

    return {"model": {"slope": float(slope), "intercept": float(intercept)}, "predictions": preds}


def analyze_goal_feasibility(goals: List[Dict[str, Any]], monthly_cashflow: float) -> Dict[str, Any]:
    """Assess feasibility of financial goals given current monthly cashflow.

    Each goal: {goal_name, target_amount, current_amount, deadline (YYYY-MM-DD)}
    Returns required monthly savings and a simple feasibility rating.
    """
    out = []
    for g in goals:
        name = g.get("goal_name") or g.get("name") or "unnamed"
        target = float(g.get("target_amount", 0) or 0)
        current = float(g.get("current_amount", 0) or 0)
        deadline = g.get("deadline")
        remaining = max(0.0, target - current)
        months_left = None
        if deadline:
            try:
                dt = _parse_date(deadline)
                today = datetime.now()
                months_left = max(1, (dt.year - today.year) * 12 + (dt.month - today.month))
            except Exception:
                months_left = None

        if months_left and months_left > 0:
            required_monthly = remaining / months_left
        else:
            required_monthly = remaining

        feasible = "unknown"
        if monthly_cashflow <= 0:
            feasible = "not_feasible"
        else:
            if required_monthly <= monthly_cashflow * 0.5:
                feasible = "feasible"
            elif required_monthly <= monthly_cashflow:
                feasible = "challenging"
            else:
                feasible = "not_feasible"

        out.append({
            "goal_name": name,
            "target_amount": target,
            "current_amount": current,
            "months_left": months_left,
            "required_monthly": round(required_monthly, 2),
            "feasibility": feasible,
        })

    return {"goals": out}

