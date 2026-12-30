from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

from src.policies import (
    DEFAULT_BUDGET,
    DEFAULT_COST,
    DEFAULT_MARGIN,
    DEFAULT_SAVE_RATE,
    POLICIES,
    compare_policies,
)


ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "reports"

PREDICTIONS_PATH = RESULTS_DIR / "predictions.parquet"


def add_segments(df):
    customers = df.copy()

    customers["customer_type"] = np.where(
        customers["is_wholesale"],
        "Wholesale",
        "Retail",
    )

    customers["purchase_type"] = np.where(
        customers["is_repeat"],
        "Repeat",
        "Single-order",
    )

    customers["geography"] = np.select(
        [
            customers["country"].isna()
            | customers["country"].eq("Unknown"),
            customers["is_uk"],
        ],
        [
            "Unknown",
            "UK",
        ],
        default="International",
    )

    return customers


SEGMENTS = {
    "customer_type": "Customer type",
    "purchase_type": "Purchase behaviour",
    "geography": "Geography",
}


def model_metrics(group):
    actual = group["churn"]
    predicted = group["churn_probability"]

    customers = len(group)

    churners = int(actual.sum())
    returning = customers - churners

    # Ranking metrics need both outcome classes.
    if actual.nunique() == 2:
        roc_auc = roc_auc_score(actual, predicted)
        pr_auc = average_precision_score(actual, predicted)
    else:
        roc_auc = np.nan
        pr_auc = np.nan

    actual_rate = actual.mean()
    mean_prediction = predicted.mean()

    return {
        "customers": customers,
        "churners": churners,
        "returning_customers": returning,
        "churn_rate_pct": actual_rate * 100,
        "predicted_risk_pct": mean_prediction * 100,
        "calibration_gap_pp": (
            mean_prediction - actual_rate
        ) * 100,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier_score_loss(actual, predicted),
        "median_spend": group["spend_90d"].median(),
        "mean_spend": group["spend_90d"].mean(),
        "small_sample": (
            customers < 50
            or churners < 10
            or returning < 10
        ),
    }


def add_financial_outcomes(decisions):
    df = decisions.copy()

    # Historical outcomes enter the calculation after selection.
    df["contact_cost"] = np.where(
        df["target"],
        DEFAULT_COST,
        0.0,
    )

    df["recovered_margin"] = np.where(
        df["target"],
        df["churn"]
        * DEFAULT_SAVE_RATE
        * DEFAULT_MARGIN
        * df["expected_spend"],
        0.0,
    )

    df["simulated_profit"] = (
        df["recovered_margin"] - df["contact_cost"]
    )

    return df


def business_metrics(group, campaign_profit):
    selected = group[group["target"]]

    contacts = len(selected)
    customers = len(group)

    expenditure = group["contact_cost"].sum()
    recovered = group["recovered_margin"].sum()
    profit = group["simulated_profit"].sum()

    roi = (
        profit / expenditure * 100
        if expenditure > 0
        else np.nan
    )

    # A percentage contribution is most useful for profitable campaigns.
    contribution = (
        profit / campaign_profit * 100
        if campaign_profit > 0.005
        else np.nan
    )

    return {
        "contacts": contacts,
        "target_rate_pct": contacts / customers * 100,
        "churners_targeted": int(selected["churn"].sum()),
        "campaign_cost": expenditure,
        "recovered_margin": recovered,
        "net_profit": profit,
        "roi_pct": roi,
        "profit_contribution_pct": contribution,
    }


def audit_window(customers, cutoff):
    customers = add_segments(customers)

    model_rows = []
    policy_rows = []

    # Allocate one campaign budget across the full population.
    summary, decisions = compare_policies(
        customers,
        budget=DEFAULT_BUDGET,
        cost=DEFAULT_COST,
        margin=DEFAULT_MARGIN,
        save_rate=DEFAULT_SAVE_RATE,
    )

    campaign_totals = summary.set_index("policy")

    for column, dimension in SEGMENTS.items():
        for segment, group in customers.groupby(column):
            model_rows.append({
                "cutoff": cutoff,
                "dimension": dimension,
                "segment": segment,
                **model_metrics(group),
            })

    for policy, decision_table in decisions.items():
        evaluated = add_financial_outcomes(decision_table)

        campaign_profit = campaign_totals.loc[
            policy, "net_profit"
        ]

        for column, dimension in SEGMENTS.items():
            for segment, group in evaluated.groupby(column):
                policy_rows.append({
                    "cutoff": cutoff,
                    "policy": policy,
                    "strategy": POLICIES[policy],
                    "dimension": dimension,
                    "segment": segment,
                    "customers": len(group),
                    **business_metrics(group, campaign_profit),
                })

    model_report = pd.DataFrame(model_rows)
    policy_report = pd.DataFrame(policy_rows)

    # Each dimension is a different partition of the same population.
    for dimension in SEGMENTS.values():
        population = model_report[
            model_report["dimension"] == dimension
        ]

        assert population["customers"].sum() == len(customers)

        assert population["churners"].sum() == customers["churn"].sum()

        for policy in POLICIES:
            slices = policy_report[
                (policy_report["dimension"] == dimension)
                & (policy_report["policy"] == policy)
            ]

            expected = campaign_totals.loc[policy]

            assert slices["contacts"].sum() == expected["contacts"]

            assert slices["customers"].sum() == len(customers)

            assert np.isclose(
                slices["campaign_cost"].sum(),
                expected["campaign_cost"],
                atol=1e-8,
                rtol=0,
            )

            assert np.isclose(
                slices["net_profit"].sum(),
                expected["net_profit"],
                atol=1e-8,
                rtol=0,
            )

            assert np.isclose(
                slices["recovered_margin"].sum(),
                expected["recovered_margin"],
                atol=1e-8,
                rtol=0,
            )

    return model_report, policy_report


def wholesale_sensitivity(customers, cutoff):
    scenarios = {
        "All customers": customers,
        "Retail customers only": customers[
            ~customers["is_wholesale"]
        ],
    }

    rows = []

    for scenario, population in scenarios.items():
        if population.empty:
            continue

        # Rerank the remaining eligible population with the same budget.
        summary, _ = compare_policies(
            population,
            budget=DEFAULT_BUDGET,
            cost=DEFAULT_COST,
            margin=DEFAULT_MARGIN,
            save_rate=DEFAULT_SAVE_RATE,
        )

        for result in summary.itertuples(index=False):
            rows.append({
                "cutoff": cutoff,
                "scenario": scenario,
                "policy": result.policy,
                "strategy": result.strategy,
                "eligible_customers": len(population),
                "contacts": result.contacts,
                "campaign_cost": result.campaign_cost,
                "net_profit": result.net_profit,
                "roi_pct": result.roi_pct,
            })

    return pd.DataFrame(rows)


def profit_concentration(customers, cutoff):
    _, decisions = compare_policies(customers)

    selected = add_financial_outcomes(decisions["C"])
    selected = selected[selected["target"]].copy()

    positive = selected[
        selected["simulated_profit"] > 0
    ].sort_values(
        "simulated_profit",
        ascending=False,
    )

    total_positive_profit = positive["simulated_profit"].sum()
    net_profit = selected["simulated_profit"].sum()

    rows = []

    for n in [1, 5, 10, 20]:
        top = positive.head(n)

        top_profit = top["simulated_profit"].sum()

        share = (
            top_profit / total_positive_profit * 100
            if total_positive_profit > 0
            else np.nan
        )

        rows.append({
            "cutoff": cutoff,
            "top_n": n,
            "positive_contributors": len(positive),
            "top_customer_profit": top_profit,
            "share_of_positive_profit_pct": share,
            "total_campaign_profit": net_profit,
            "profit_without_top_n": net_profit - top_profit,
        })

    return pd.DataFrame(rows)


def print_final_results(
    model_report,
    policy_report,
    sensitivity_report,
    concentration_report,
):
    final_cutoff = model_report["cutoff"].max()

    final_model = model_report[
        model_report["cutoff"] == final_cutoff
    ]

    final_policy = policy_report[
        policy_report["cutoff"] == final_cutoff
    ]

    final_value = final_policy[
        final_policy["policy"] == "C"
    ]

    final_sensitivity = sensitivity_report[
        sensitivity_report["cutoff"] == final_cutoff
    ]

    final_concentration = concentration_report[
        concentration_report["cutoff"] == final_cutoff
    ]

    print("\n--- FINAL TEST: MODEL PERFORMANCE BY SEGMENT ---")

    print(
        final_model[[
            "segment",
            "customers",
            "churn_rate_pct",
            "predicted_risk_pct",
            "calibration_gap_pp",
            "roc_auc",
            "pr_auc",
            "brier_score",
            "small_sample",
        ]].round(4).to_string(index=False)
    )

    print("\n--- FINAL TEST: EXPECTED-VALUE TARGETING ---")

    print(
        final_value[[
            "segment",
            "customers",
            "contacts",
            "target_rate_pct",
            "churners_targeted",
            "campaign_cost",
            "net_profit",
            "roi_pct",
            "profit_contribution_pct",
        ]].round(2).to_string(index=False)
    )

    print("\n--- FINAL TEST: PROFIT BY POLICY AND SEGMENT ---")

    comparison = final_policy.pivot(
        index=["dimension", "segment"],
        columns="strategy",
        values="net_profit",
    )

    print(comparison.round(2).to_string())

    print("\n--- WHOLESALE SENSITIVITY ---")

    print(
        final_sensitivity[[
            "scenario",
            "strategy",
            "eligible_customers",
            "contacts",
            "net_profit",
            "roi_pct",
        ]].round(2).to_string(index=False)
    )

    print("\n--- PROFIT CONCENTRATION: EXPECTED VALUE ---")

    print(
        final_concentration[[
            "top_n",
            "positive_contributors",
            "top_customer_profit",
            "share_of_positive_profit_pct",
            "profit_without_top_n",
        ]].round(2).to_string(index=False)
    )

    print("\n--- SEGMENTS REQUIRING CAUTION ---")

    small = final_model[final_model["small_sample"]]

    if small.empty:
        print("No small-sample flags.")
    else:
        print(
            small[[
                "segment",
                "customers",
                "churners",
                "returning_customers",
            ]].to_string(index=False)
        )

    print("\n--- VALIDATION ---")
    print("All segment populations reconcile.")
    print("All campaign costs reconcile.")
    print("All policy profits reconcile.")
    print("All targeting counts reconcile.")


def run_slice_audit():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_parquet(PREDICTIONS_PATH)

    if predictions.duplicated(["customer_id", "cutoff"]).any():
        raise ValueError("Duplicate customers within an evaluation window.")

    model_reports = []
    policy_reports = []
    sensitivity_reports = []
    concentration_reports = []

    print("Running customer slice audit...")

    for cutoff, customers in predictions.groupby("cutoff"):
        print(
            f"Evaluating {cutoff.date()} "
            f"with {len(customers):,} customers"
        )

        model_report, policy_report = audit_window(
            customers,
            cutoff,
        )

        sensitivity = wholesale_sensitivity(
            customers,
            cutoff,
        )

        concentration = profit_concentration(
            customers,
            cutoff,
        )

        model_reports.append(model_report)
        policy_reports.append(policy_report)
        sensitivity_reports.append(sensitivity)
        concentration_reports.append(concentration)

    model_report = pd.concat(
        model_reports,
        ignore_index=True,
    )

    policy_report = pd.concat(
        policy_reports,
        ignore_index=True,
    )

    sensitivity_report = pd.concat(
        sensitivity_reports,
        ignore_index=True,
    )

    concentration_report = pd.concat(
        concentration_reports,
        ignore_index=True,
    )

    model_report.to_csv(
        REPORT_DIR / "slice_model_metrics.csv",
        index=False,
    )

    policy_report.to_csv(
        REPORT_DIR / "slice_policy_metrics.csv",
        index=False,
    )

    sensitivity_report.to_csv(
        REPORT_DIR / "wholesale_sensitivity.csv",
        index=False,
    )

    concentration_report.to_csv(
        REPORT_DIR / "profit_concentration.csv",
        index=False,
    )

    print_final_results(
        model_report,
        policy_report,
        sensitivity_report,
        concentration_report,
    )

    print("\nSlice audit reports saved successfully.")


if __name__ == "__main__":
    run_slice_audit()