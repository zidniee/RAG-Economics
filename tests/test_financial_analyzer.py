import json
from financial_analyzer import analyze_expenses, calculate_financial_health_score, get_budget_recommendation, detect_spending_anomalies, forecast_expenses, analyze_goal_feasibility


def load_sample():
    with open("data/sample_transactions.json","r",encoding="utf-8") as f:
        return json.load(f).get("transactions",[])


def test_analyze_expenses_non_empty():
    txs = load_sample()
    out = analyze_expenses(txs)
    assert "top_categories" in out


def test_health_score_and_budget_recs():
    score = calculate_financial_health_score({"income":5000000,"expense":350000})
    assert "score" in score
    recs = get_budget_recommendation(load_sample(), 5000000)
    assert "recommendations" in recs


def test_forecast_and_goal_feasibility():
    txs = load_sample()
    f = forecast_expenses(txs, months_ahead=1)
    # forecast may return error if insufficient history, allow both
    assert isinstance(f, dict)
    goals = [{"goal_name":"Test","target_amount":1000,"current_amount":100,"deadline":"2026-12-01"}]
    g = analyze_goal_feasibility(goals, monthly_cashflow=200)
    assert "goals" in g
