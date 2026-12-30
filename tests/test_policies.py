import numpy as np
import pandas as pd
import pytest

from src.policies import (
    compare_policies,
    evaluate_policy,
    score_customers,
    select_customers,
    validate_settings,
)


@pytest.fixture
def customers():
    return pd.DataFrame({
        "customer_id": ["A", "B", "C", "D"],
        "recency_days": [80, 20, 45, 10],
        "churn_probability": [0.90, 0.50, 0.95, 0.20],
        "spend_90d": [100.0, 2000.0, 50.0, 400.0],
        "churn": [1, 1, 0, 0],
    })


def test_expected_value_formula(customers):
    scored = score_customers(customers)

    customer_a = scored.iloc[0]
    customer_b = scored.iloc[1]

    assert customer_a["expected_value"] == pytest.approx(-8.25)
    assert customer_b["expected_value"] == pytest.approx(60.00)


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_budget_is_never_exceeded(customers, policy):
    decisions = select_customers(
        customers,
        policy=policy,
        budget=40,
        cost=15,
    )

    contacts = decisions["target"].sum()

    assert contacts <= 2
    assert contacts * 15 <= 40


def test_expected_value_policy_skips_negative_values(customers):
    decisions = select_customers(
        customers,
        policy="C",
        budget=1000,
    )

    selected = decisions[decisions["target"]]

    assert (selected["expected_value"] > 0).all()
    assert selected["customer_id"].tolist() == ["B"]


def test_break_even_customer_is_skipped(customers):
    customer = customers.iloc[[0]].copy()

    customer["churn_probability"] = 0.50
    customer["spend_90d"] = 400.0

    decisions = select_customers(customer, policy="C")

    assert decisions.iloc[0]["expected_value"] == pytest.approx(0)
    assert not decisions.iloc[0]["target"]


def test_zero_budget(customers):
    summary, decisions = compare_policies(
        customers,
        budget=0,
    )

    assert (summary["contacts"] == 0).all()
    assert (summary["net_profit"] == 0).all()
    assert summary["roi_pct"].isna().all()

    for decision in decisions.values():
        assert not decision["target"].any()


def test_zero_save_rate(customers):
    decisions = select_customers(
        customers,
        policy="C",
        save_rate=0,
    )

    assert not decisions["target"].any()
    assert (decisions["expected_value"] == -15).all()


@pytest.mark.parametrize(
    "policy, expected_customer",
    [
        ("A", "A"),
        ("B", "C"),
        ("C", "B"),
    ],
)
def test_policy_ranking(customers, policy, expected_customer):
    decisions = select_customers(
        customers,
        policy=policy,
        budget=15,
    )

    selected = decisions.loc[
        decisions["target"], "customer_id"
    ].tolist()

    assert selected == [expected_customer]


@pytest.mark.parametrize("policy", ["A", "B", "C"])
def test_outcomes_do_not_affect_selection(customers, policy):
    changed = customers.copy()

    # Reverse every historical outcome.
    # Targeting decisions should still be identical.
    changed["churn"] = 1 - changed["churn"]

    original = select_customers(
        customers,
        policy=policy,
        budget=30,
    )

    updated = select_customers(
        changed,
        policy=policy,
        budget=30,
    )

    pd.testing.assert_series_equal(
        original["target"],
        updated["target"],
    )


def test_simulated_profit_and_roi(customers):
    decisions = select_customers(
        customers,
        policy="C",
        budget=15,
    )

    result = evaluate_policy(
        decisions,
        budget=15,
    )

    # Customer B churned and spent 2000.
    # Recovered margin = 2000 * 0.25 * 0.30 = 150.
    # Net profit = 150 - 15 = 135.

    assert result["contacts"] == 1
    assert result["campaign_cost"] == pytest.approx(15)
    assert result["recovered_margin"] == pytest.approx(150)
    assert result["net_profit"] == pytest.approx(135)
    assert result["roi_pct"] == pytest.approx(900)


def test_unused_budget(customers):
    decisions = select_customers(
        customers,
        policy="C",
        budget=100,
    )

    result = evaluate_policy(
        decisions,
        budget=100,
    )

    assert result["contacts"] == 1
    assert result["unspent_budget"] == pytest.approx(85)


def test_no_customer_selected_twice(customers):
    duplicate = pd.concat(
        [customers, customers.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="one row per customer"):
        select_customers(duplicate, policy="C")


def test_fractional_contact_cost(customers):
    decisions = select_customers(
        customers,
        policy="A",
        budget=0.30,
        cost=0.10,
    )

    assert decisions["target"].sum() == 3


@pytest.mark.parametrize(
    "budget, cost, margin, save_rate",
    [
        (-100, 15, 0.30, 0.25),
        (100, 0, 0.30, 0.25),
        (100, 15, 1.50, 0.25),
        (100, 15, 0.30, -0.10),
        (100, 15, 0.30, 1.10),
        (np.nan, 15, 0.30, 0.25),
    ],
)
def test_invalid_campaign_settings(budget, cost, margin, save_rate):
    with pytest.raises(ValueError):
        validate_settings(budget, cost, margin, save_rate)