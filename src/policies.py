from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "reports"

DEFAULT_BUDGET = 2850
DEFAULT_COST = 15
DEFAULT_MARGIN = 0.30
DEFAULT_SAVE_RATE = 0.25

POLICIES = {
    "A": "Recency",
    "B": "Churn risk",
    "C": "Expected value",
}


def validate_settings(budget, cost, margin, save_rate):
    if not np.isfinite([budget, cost, margin, save_rate]).all():
        raise ValueError("Campaign settings must be finite.")

    if budget < 0:
        raise ValueError("Budget cannot be negative.")

    if cost <= 0:
        raise ValueError("Contact cost must be positive.")

    if not 0 <= margin <= 1:
        raise ValueError("Margin must be between 0 and 1.")

    if not 0 <= save_rate <= 1:
        raise ValueError("Save rate must be between 0 and 1.")


def contact_limit(budget, cost, customer_count):
    # Decimal avoids losing a contact due to floating-point rounding.
    slots = int(Decimal(str(budget)) // Decimal(str(cost)))

    return min(slots, customer_count)


def score_customers(
    customers,
    cost=DEFAULT_COST,
    margin=DEFAULT_MARGIN,
    save_rate=DEFAULT_SAVE_RATE,
):
    scored = customers.copy().reset_index(drop=True)

    required = [
        "customer_id",
        "recency_days",
        "churn_probability",
        "spend_90d",
    ]

    if scored[required].isna().any().any():
        raise ValueError("Missing values in targeting inputs.")

    if not scored["churn_probability"].between(0, 1).all():
        raise ValueError("Invalid churn probabilities.")

    if (scored["spend_90d"] < 0).any():
        raise ValueError("Expected spending cannot be negative.")

    scored["expected_spend"] = scored["spend_90d"]

    scored["expected_value"] = (
        scored["churn_probability"]
        * save_rate
        * margin
        * scored["expected_spend"]
        - cost
    )

    scored["expected_value"] = scored["expected_value"].round(10)

    denominator = (
        scored["churn_probability"] * save_rate * margin
    )

    scored["break_even_spend"] = np.divide(
        cost,
        denominator,
        out=np.full(len(scored), np.inf),
        where=denominator.to_numpy() > 0,
    )

    return scored


def select_customers(
    customers,
    policy,
    budget=DEFAULT_BUDGET,
    cost=DEFAULT_COST,
    margin=DEFAULT_MARGIN,
    save_rate=DEFAULT_SAVE_RATE,
):
    validate_settings(budget, cost, margin, save_rate)

    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")

    if not customers["customer_id"].is_unique:
        raise ValueError("Each campaign needs one row per customer.")

    scored = score_customers(
        customers,
        cost=cost,
        margin=margin,
        save_rate=save_rate,
    )

    slots = contact_limit(budget, cost, len(scored))

    ranking_columns = {
        "A": "recency_days",
        "B": "churn_probability",
        "C": "expected_value",
    }

    ranking = ranking_columns[policy]

    # Customer ID provides a reproducible tie-break.
    ranked = scored.sort_values(
        [ranking, "customer_id"],
        ascending=[False, True],
        kind="stable",
    )

    if policy == "C":
        ranked = ranked[ranked["expected_value"] > 0]

    selected_indices = ranked.head(slots).index

    scored["target"] = False
    scored.loc[selected_indices, "target"] = True

    scored["decision"] = np.where(
        scored["target"],
        "Target",
        "Skip",
    )

    scored["policy"] = policy

    assert scored["target"].sum() <= slots

    if policy == "C":
        assert (
            scored.loc[scored["target"], "expected_value"] > 0
        ).all()

    return scored


def evaluate_policy(
    decisions,
    budget=DEFAULT_BUDGET,
    cost=DEFAULT_COST,
    margin=DEFAULT_MARGIN,
    save_rate=DEFAULT_SAVE_RATE,
):
    validate_settings(budget, cost, margin, save_rate)

    if not decisions["churn"].isin([0, 1]).all():
        raise ValueError("Historical outcomes must be 0 or 1.")

    selected = decisions[decisions["target"]].copy()

    contacts = len(selected)

    campaign_cost = float(Decimal(str(cost)) * contacts)

    # Outcomes are used only after the campaign has been selected.
    recovered_margin = (
        selected["churn"]
        * save_rate
        * margin
        * selected["expected_spend"]
    ).sum()

    simulated_profit = recovered_margin - campaign_cost

    expected_profit = selected["expected_value"].sum()

    roi = (
        simulated_profit / campaign_cost * 100
        if campaign_cost > 0
        else np.nan
    )

    assert campaign_cost <= budget + 1e-8

    return {
        "contacts": contacts,
        "campaign_cost": campaign_cost,
        "unspent_budget": budget - campaign_cost,
        "actual_churners_targeted": int(selected["churn"].sum()),
        "expected_profit": expected_profit,
        "recovered_margin": recovered_margin,
        "net_profit": simulated_profit,
        "roi_pct": roi,
    }


def compare_policies(
    customers,
    budget=DEFAULT_BUDGET,
    cost=DEFAULT_COST,
    margin=DEFAULT_MARGIN,
    save_rate=DEFAULT_SAVE_RATE,
):
    summaries = []
    decisions = {}

    for policy, name in POLICIES.items():
        selected = select_customers(
            customers,
            policy=policy,
            budget=budget,
            cost=cost,
            margin=margin,
            save_rate=save_rate,
        )

        metrics = evaluate_policy(
            selected,
            budget=budget,
            cost=cost,
            margin=margin,
            save_rate=save_rate,
        )

        summaries.append({
            "policy": policy,
            "strategy": name,
            **metrics,
        })

        decisions[policy] = selected

    return pd.DataFrame(summaries), decisions


def build_customer_decisions(decisions):
    columns = [
        "customer_id",
        "recency_days",
        "churn_probability",
        "expected_spend",
        "expected_value",
        "break_even_spend",
        "is_repeat",
        "is_wholesale",
        "country",
        "churn",
    ]

    customer_table = decisions["C"][columns].copy()

    for policy in POLICIES:
        customer_table[f"policy_{policy}"] = (
            decisions[policy]["decision"]
        )

    customer_table["disagreement"] = (
        customer_table[
            ["policy_A", "policy_B", "policy_C"]
        ].nunique(axis=1) > 1
    )

    return customer_table


def run_policy_analysis():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_parquet(
        RESULTS_DIR / "predictions.parquet"
    )

    all_results = []

    # Evaluate the same cash budget across every out-of-time window.
    for cutoff, customers in predictions.groupby("cutoff"):
        summary, _ = compare_policies(customers)

        summary.insert(0, "cutoff", cutoff)

        all_results.append(summary)

    historical_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    historical_results.to_csv(
        REPORT_DIR / "policy_backtest.csv",
        index=False,
    )

    final_cutoff = predictions["cutoff"].max()

    final_customers = predictions[
        predictions["cutoff"] == final_cutoff
    ].copy()

    summary, decisions = compare_policies(final_customers)

    customer_table = build_customer_decisions(decisions)

    summary.to_csv(
        RESULTS_DIR / "policy_summary.csv",
        index=False,
    )

    customer_table.to_csv(
        RESULTS_DIR / "customer_decisions.csv",
        index=False,
    )

    print("\n--- CAMPAIGN SETTINGS ---")

    print(f"Test cutoff: {final_cutoff.date()}")
    print(f"Eligible customers: {len(final_customers):,}")
    print(f"Budget: ${DEFAULT_BUDGET:,.2f}")
    print(f"Contact cost: ${DEFAULT_COST:,.2f}")
    print(f"Gross margin: {DEFAULT_MARGIN:.0%}")
    print(f"Save rate: {DEFAULT_SAVE_RATE:.0%}")

    print(
        "Maximum contacts:",
        contact_limit(
            DEFAULT_BUDGET,
            DEFAULT_COST,
            len(final_customers),
        ),
    )

    print("\n--- FINAL POLICY COMPARISON ---")

    print(summary.round(2).to_string(index=False))

    print("\n--- PROFIT ACROSS ALL WINDOWS ---")

    profit_table = historical_results.pivot(
        index="cutoff",
        columns="strategy",
        values="net_profit",
    )

    print(profit_table.round(2).to_string())

    print("\n--- DEFAULT CAMPAIGN RESULT ---")

    best = summary.loc[summary["net_profit"].idxmax()]

    if best["net_profit"] > 0:
        print(f"Highest simulated profit: {best['strategy']}")
        print(f"Net profit: ${best['net_profit']:,.2f}")
        print(f"ROI: {best['roi_pct']:.2f}%")
    else:
        print("No campaign produced positive simulated profit.")
        print("Preserve the budget under these assumptions.")

    profitable = (
        customer_table["expected_value"] > 0
    ).sum()

    print(f"\nPositive expected-value customers: {profitable:,}")

    print(
        "Customers with policy disagreements:",
        int(customer_table["disagreement"].sum()),
    )

    print("\n--- EXAMPLE POLICY DISAGREEMENTS ---")

    examples = customer_table[
        customer_table["disagreement"]
    ].sort_values("expected_value", ascending=False)

    print(
        examples[[
            "customer_id",
            "churn_probability",
            "expected_spend",
            "expected_value",
            "policy_A",
            "policy_B",
            "policy_C",
        ]].head(10).round(3).to_string(index=False)
    )

    print("\nAll campaign budgets respected.")
    print("Saved policy comparisons and customer decisions.")


if __name__ == "__main__":
    run_policy_analysis()