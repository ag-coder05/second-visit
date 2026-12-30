from pathlib import Path

import numpy as np
import pandas as pd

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

N_BOOTSTRAPS = 1000
RANDOM_SEED = 42

SAVE_RATES = list(range(0, 61, 5))
MARGINS = list(range(0, 61, 5))


def load_test_customers():
    df = pd.read_csv(
        RESULTS_DIR / "test_predictions.csv",
        dtype={"customer_id": "string"},
    )

    if df.empty:
        raise ValueError("The final test population is empty.")

    if not df["customer_id"].is_unique:
        raise ValueError("Expected one row per test customer.")

    if df["cutoff"].nunique() != 1:
        raise ValueError("Expected a single test window.")

    return df


def bootstrap_sample(customers, rng):
    indices = rng.integers(
        low=0,
        high=len(customers),
        size=len(customers),
    )

    sample = customers.iloc[indices].copy()

    # Repeated customers are independent bootstrap observations.
    # Sort first so ties retain the original customer-ID ordering.
    sample = sample.sort_values(
        "customer_id",
        kind="stable",
    ).reset_index(drop=True)

    sample["original_customer_id"] = sample["customer_id"]

    sample["customer_id"] = np.arange(len(sample))

    return sample


def run_bootstrap(
    customers,
    n_bootstraps=N_BOOTSTRAPS,
    seed=RANDOM_SEED,
    show_progress=True,
):
    if n_bootstraps < 1:
        raise ValueError("At least one bootstrap sample is required.")

    rng = np.random.default_rng(seed)

    rows = []

    for iteration in range(1, n_bootstraps + 1):
        sample = bootstrap_sample(customers, rng)

        # All policies see the same resampled population.
        summary, _ = compare_policies(sample)

        profits = summary.set_index("policy")["net_profit"]

        if (summary["campaign_cost"] > DEFAULT_BUDGET + 1e-8).any():
            raise AssertionError("Bootstrap campaign exceeded its budget.")

        rows.append({
            "iteration": iteration,
            "A": profits["A"],
            "B": profits["B"],
            "C": profits["C"],
            "C_minus_A": profits["C"] - profits["A"],
            "C_minus_B": profits["C"] - profits["B"],
            "B_minus_A": profits["B"] - profits["A"],
        })

        if show_progress and (
            iteration % 100 == 0
            or iteration == n_bootstraps
        ):
            print(
                f"Bootstrap samples completed: "
                f"{iteration:,}/{n_bootstraps:,}"
            )

    return pd.DataFrame(rows)


def summarize_distribution(values):
    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Bootstrap results contain invalid values.")

    lower, upper = np.percentile(values, [2.5, 97.5])

    return {
        "bootstrap_mean": values.mean(),
        "bootstrap_median": np.median(values),
        "bootstrap_std": (
            values.std(ddof=1) if len(values) > 1 else 0.0
        ),
        "ci_lower": lower,
        "ci_upper": upper,
        "positive_share_pct": (values > 0).mean() * 100,
        "negative_share_pct": (values < 0).mean() * 100,
        "zero_share_pct": (values == 0).mean() * 100,
    }


def summarize_bootstrap(customers, draws):
    original, _ = compare_policies(customers)

    observed = original.set_index("policy")["net_profit"]

    rows = []

    for policy, strategy in POLICIES.items():
        distribution = summarize_distribution(draws[policy])

        rows.append({
            "policy": policy,
            "strategy": strategy,
            "original_profit": observed[policy],
            "bootstrap_samples": len(draws),
            **distribution,
        })

    return pd.DataFrame(rows)


def summarize_differences(customers, draws):
    original, _ = compare_policies(customers)

    observed = original.set_index("policy")["net_profit"]

    comparisons = [
        ("C", "A"),
        ("C", "B"),
        ("B", "A"),
    ]

    rows = []

    for first, second in comparisons:
        column = f"{first}_minus_{second}"

        distribution = summarize_distribution(draws[column])

        rows.append({
            "comparison": (
                f"{POLICIES[first]} vs {POLICIES[second]}"
            ),
            "first_policy": first,
            "second_policy": second,
            "original_difference": (
                observed[first] - observed[second]
            ),
            "bootstrap_samples": len(draws),
            **distribution,
        })

    return pd.DataFrame(rows)


def build_heatmap(
    customers,
    save_rates=SAVE_RATES,
    margins=MARGINS,
):
    rows = []

    for save_rate_pct in save_rates:
        for margin_pct in margins:
            save_rate = save_rate_pct / 100
            margin = margin_pct / 100

            # Reapply selection because the profitable set can change.
            summary, _ = compare_policies(
                customers,
                budget=DEFAULT_BUDGET,
                cost=DEFAULT_COST,
                save_rate=save_rate,
                margin=margin,
            )

            for result in summary.itertuples(index=False):
                if result.contacts == 0:
                    outcome = "No contacts"
                elif result.net_profit > 0.005:
                    outcome = "Profit"
                elif result.net_profit < -0.005:
                    outcome = "Loss"
                else:
                    outcome = "Break-even"

                rows.append({
                    "policy": result.policy,
                    "strategy": result.strategy,
                    "save_rate_pct": save_rate_pct,
                    "margin_pct": margin_pct,
                    "contacts": result.contacts,
                    "campaign_cost": result.campaign_cost,
                    "expected_profit": result.expected_profit,
                    "net_profit": result.net_profit,
                    "roi_pct": result.roi_pct,
                    "outcome": outcome,
                })

    return pd.DataFrame(rows)


def grid_break_even(heatmap):
    rows = []

    for (policy, margin), group in heatmap.groupby(
        ["policy", "margin_pct"]
    ):
        profitable = group[
            group["net_profit"] > 0.005
        ].sort_values("save_rate_pct")

        if profitable.empty:
            minimum = np.nan
            profit = np.nan
        else:
            first = profitable.iloc[0]
            minimum = first["save_rate_pct"]
            profit = first["net_profit"]

        rows.append({
            "policy": policy,
            "strategy": POLICIES[policy],
            "margin_pct": margin,
            "first_profitable_save_rate_pct": minimum,
            "profit_at_first_positive_point": profit,
        })

    return pd.DataFrame(rows)


def fixed_selection_break_even(customers):
    # Hold the default selected customers fixed for this calculation.
    _, decisions = compare_policies(customers)

    rows = []

    for policy, decision_table in decisions.items():
        selected = decision_table[decision_table["target"]]

        cost = len(selected) * DEFAULT_COST

        churner_spend = (
            selected["churn"] * selected["expected_spend"]
        ).sum()

        if churner_spend > 0:
            required_save_rate = (
                cost / (DEFAULT_MARGIN * churner_spend)
            )

            required_margin = (
                cost / (DEFAULT_SAVE_RATE * churner_spend)
            )
        else:
            required_save_rate = np.nan
            required_margin = np.nan

        rows.append({
            "policy": policy,
            "strategy": POLICIES[policy],
            "contacts": len(selected),
            "campaign_cost": cost,
            "observed_churner_spend": churner_spend,
            "break_even_save_rate_pct": required_save_rate * 100,
            "break_even_margin_pct": required_margin * 100,
        })

    return pd.DataFrame(rows)


def validate_results(customers, draws, summary, heatmap):
    original, _ = compare_policies(customers)

    assert len(draws) == N_BOOTSTRAPS

    assert len(heatmap) == (
        len(POLICIES) * len(SAVE_RATES) * len(MARGINS)
    )

    assert (summary["ci_lower"] <= summary["ci_upper"]).all()

    assert np.allclose(
        draws["C_minus_A"],
        draws["C"] - draws["A"],
    )

    assert np.allclose(
        draws["C_minus_B"],
        draws["C"] - draws["B"],
    )

    assert (heatmap["campaign_cost"] <= DEFAULT_BUDGET + 1e-8).all()

    default_grid = heatmap[
        (heatmap["save_rate_pct"] == round(DEFAULT_SAVE_RATE * 100))
        & (heatmap["margin_pct"] == round(DEFAULT_MARGIN * 100))
    ].set_index("policy")

    original = original.set_index("policy")

    for policy in POLICIES:
        assert np.isclose(
            default_grid.loc[policy, "net_profit"],
            original.loc[policy, "net_profit"],
        )

        assert (
            default_grid.loc[policy, "contacts"]
            == original.loc[policy, "contacts"]
        )

    zero_effect = heatmap[
        (heatmap["policy"] == "C")
        & (
            (heatmap["margin_pct"] == 0)
            | (heatmap["save_rate_pct"] == 0)
        )
    ]

    assert (zero_effect["contacts"] == 0).all()
    assert (zero_effect["net_profit"] == 0).all()


def run_uncertainty_analysis():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    customers = load_test_customers()

    print("--- PROFIT UNCERTAINTY ANALYSIS ---")
    print(f"Test customers: {len(customers):,}")
    print(f"Bootstrap samples: {N_BOOTSTRAPS:,}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Budget: ${DEFAULT_BUDGET:,.2f}")

    print("\nRunning paired customer bootstrap...")

    draws = run_bootstrap(customers)

    summary = summarize_bootstrap(customers, draws)

    differences = summarize_differences(customers, draws)

    print("\nEvaluating save-rate and margin combinations...")

    heatmap = build_heatmap(customers)

    grid_thresholds = grid_break_even(heatmap)

    fixed_thresholds = fixed_selection_break_even(customers)

    validate_results(
        customers,
        draws,
        summary,
        heatmap,
    )

    draws.to_csv(
        REPORT_DIR / "bootstrap_draws.csv",
        index=False,
    )

    summary.to_csv(
        REPORT_DIR / "bootstrap_summary.csv",
        index=False,
    )

    differences.to_csv(
        REPORT_DIR / "bootstrap_differences.csv",
        index=False,
    )

    heatmap.to_csv(
        REPORT_DIR / "profit_heatmap.csv",
        index=False,
    )

    grid_thresholds.to_csv(
        REPORT_DIR / "grid_break_even.csv",
        index=False,
    )

    fixed_thresholds.to_csv(
        REPORT_DIR / "fixed_break_even.csv",
        index=False,
    )

    print("\n--- BOOTSTRAP 95% CONFIDENCE INTERVALS ---")

    print(
        summary[[
            "strategy",
            "original_profit",
            "bootstrap_mean",
            "bootstrap_median",
            "ci_lower",
            "ci_upper",
            "positive_share_pct",
        ]].round(2).to_string(index=False)
    )

    print("\n--- PAIRED POLICY DIFFERENCES ---")

    print(
        differences[[
            "comparison",
            "original_difference",
            "ci_lower",
            "ci_upper",
            "positive_share_pct",
        ]].round(2).to_string(index=False)
    )

    print("\n--- BREAK-EVEN: FIXED DEFAULT SELECTION ---")

    print(
        fixed_thresholds[[
            "strategy",
            "break_even_save_rate_pct",
            "break_even_margin_pct",
        ]].round(2).to_string(index=False)
    )

    print("\n--- FIRST PROFITABLE GRID POINT AT 30% MARGIN ---")

    print(
        grid_thresholds[
            grid_thresholds["margin_pct"] == 30
        ][[
            "strategy",
            "first_profitable_save_rate_pct",
            "profit_at_first_positive_point",
        ]].round(2).to_string(index=False)
    )

    print("\n--- EXPECTED-VALUE POLICY: SELECTED SCENARIOS ---")

    scenarios = heatmap[
        (heatmap["policy"] == "C")
        & (heatmap["margin_pct"] == 30)
        & (
            heatmap["save_rate_pct"].isin(
                [0, 5, 10, 15, 20, 25, 30, 40, 50, 60]
            )
        )
    ]

    print(
        scenarios[[
            "save_rate_pct",
            "contacts",
            "campaign_cost",
            "net_profit",
            "roi_pct",
        ]].round(2).to_string(index=False)
    )

    print("\n--- VALIDATION ---")
    print("All bootstrap campaign budgets respected.")
    print("Paired profit differences reconciled.")
    print("Default heatmap results match the policy engine.")
    print(f"Total policy scenarios evaluated: {len(heatmap):,}")

    print("\nSaved uncertainty and sensitivity reports.")


if __name__ == "__main__":
    run_uncertainty_analysis()