from pathlib import Path

import numpy as np
import pandas as pd

from scipy.stats import ks_2samp

from src.clean import MONEY_SCALE


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

FEATURES = {
    "recency_days": "Recency",
    "frequency_90d": "90-day frequency",
    "frequency_180d": "180-day frequency",
    "spend_90d": "90-day spend",
    "avg_order_value": "Average order value",
    "unique_products": "Product diversity",
}

REFERENCE_CUTOFF = pd.Timestamp("2010-07-01")


def make_bins(reference, n_bins=10):
    values = reference.dropna().to_numpy(dtype=float)

    if len(values) == 0:
        raise ValueError("Reference population is empty.")

    # Use midpoints for features with only a few distinct values.
    distinct = np.unique(values)

    if len(distinct) <= n_bins:
        if len(distinct) == 1:
            value = distinct[0]

            return np.array([
                -np.inf,
                np.nextafter(value, -np.inf),
                value,
                np.inf,
            ])

        boundaries = (distinct[:-1] + distinct[1:]) / 2

    else:
        quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]

        boundaries = np.unique(
            np.quantile(values, quantiles)
        )

        # Keep the largest observed value in the final bin.
        boundaries = boundaries[boundaries < values.max()]

    return np.concatenate((
        [-np.inf],
        boundaries,
        [np.inf],
    ))


def population_stability_index(reference, current, bins):
    reference = reference.dropna().to_numpy(dtype=float)
    current = current.dropna().to_numpy(dtype=float)

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("PSI requires two non-empty populations.")

    reference_ids = np.searchsorted(
        bins[1:-1],
        reference,
        side="left",
    )

    current_ids = np.searchsorted(
        bins[1:-1],
        current,
        side="left",
    )

    n_groups = len(bins) - 1

    reference_counts = np.bincount(
        reference_ids,
        minlength=n_groups,
    )

    current_counts = np.bincount(
        current_ids,
        minlength=n_groups,
    )

    assert reference_counts.sum() == len(reference)
    assert current_counts.sum() == len(current)

    reference_pct = reference_counts / reference_counts.sum()
    current_pct = current_counts / current_counts.sum()

    # Empty bins would otherwise cause log(0).
    epsilon = 1e-6

    reference_pct = np.maximum(reference_pct, epsilon)
    current_pct = np.maximum(current_pct, epsilon)

    reference_pct /= reference_pct.sum()
    current_pct /= current_pct.sum()

    psi = np.sum(
        (current_pct - reference_pct)
        * np.log(current_pct / reference_pct)
    )

    return float(psi)


def drift_level(psi):
    if psi < 0.10:
        return "Stable"

    if psi <= 0.25:
        return "Moderate"

    return "Large"


def compare_feature(reference, current, feature, bins):
    reference_values = reference[feature].dropna()
    current_values = current[feature].dropna()

    if reference_values.empty or current_values.empty:
        raise ValueError(f"Missing observations for {feature}")

    psi = population_stability_index(
        reference_values,
        current_values,
        bins,
    )

    ks_result = ks_2samp(
        reference_values,
        current_values,
        method="asymp",
    )

    assert psi >= -1e-10
    assert 0 <= ks_result.statistic <= 1

    return {
        "feature": feature,
        "feature_name": FEATURES[feature],
        "reference_customers": len(reference_values),
        "comparison_customers": len(current_values),
        "reference_mean": reference_values.mean(),
        "comparison_mean": current_values.mean(),
        "reference_median": reference_values.median(),
        "comparison_median": current_values.median(),
        "psi": psi,
        "ks_statistic": ks_result.statistic,
        "drift_level": drift_level(psi),
        "psi_bins": len(bins) - 1,
    }


def compare_windows(df, reference, reference_bins):
    rows = []

    for cutoff, current in df.groupby("cutoff"):
        if cutoff == REFERENCE_CUTOFF:
            continue

        for feature in FEATURES:
            metrics = compare_feature(
                reference,
                current,
                feature,
                reference_bins[feature],
            )

            rows.append({
                "reference_cutoff": REFERENCE_CUTOFF,
                "comparison_cutoff": cutoff,
                **metrics,
            })

    return pd.DataFrame(rows)


def compare_seasons(df, reference_bins):
    snapshots = df.copy()

    snapshots["history_start"] = (
        snapshots["cutoff"] - pd.Timedelta(days=90)
    )

    snapshots["history_end"] = (
        snapshots["cutoff"] - pd.Timedelta(days=1)
    )

    # A January cutoff captures purchasing during the holiday quarter.
    q4_history = (
        snapshots["history_start"].dt.quarter.eq(4)
        & snapshots["history_end"].dt.quarter.eq(4)
        & (
            snapshots["history_start"].dt.year
            == snapshots["history_end"].dt.year
        )
    )

    q4_cutoff = snapshots["cutoff"].dt.quarter.eq(4)

    comparisons = {
        "Q4 purchase history": q4_history,
        "Q4 prediction cutoff": q4_cutoff,
    }

    rows = []

    for comparison, mask in comparisons.items():
        reference = snapshots[~mask]
        seasonal = snapshots[mask]

        if reference.empty or seasonal.empty:
            raise ValueError(
                f"Insufficient observations for {comparison}"
            )

        for feature in FEATURES:
            metrics = compare_feature(
                reference,
                seasonal,
                feature,
                reference_bins[feature],
            )

            rows.append({
                "comparison": comparison,
                "reference_windows": reference["cutoff"].nunique(),
                "seasonal_windows": seasonal["cutoff"].nunique(),
                **metrics,
            })

    return pd.DataFrame(rows)


def monthly_seasonality():
    transactions = pd.read_parquet(
        PROCESSED_DIR / "transactions.parquet"
    )

    df = transactions.copy()

    df["month"] = df["invoice_date"].dt.to_period("M")

    # The source data stops on 9 December 2011.
    df = df[df["month"] < pd.Period("2011-12")]

    df["is_purchase"] = ~df["is_cancellation"]

    purchases = df[df["is_purchase"]]

    activity = (
        purchases.groupby("month")
        .agg(
            purchasing_customers=("customer_id", "nunique"),
            purchase_invoices=("invoice", "nunique"),
            purchase_lines=("invoice", "size"),
        )
    )

    revenue = (
        df.groupby("month")["revenue_units"]
        .sum()
        .div(MONEY_SCALE)
        .rename("net_revenue_gbp")
    )

    monthly = activity.join(revenue).reset_index()

    monthly["quarter"] = monthly["month"].dt.quarter

    monthly["season"] = np.where(
        monthly["quarter"] == 4,
        "Q4",
        "Non-Q4",
    )

    monthly["calendar_days"] = monthly["month"].dt.days_in_month

    monthly["revenue_per_day"] = (
        monthly["net_revenue_gbp"]
        / monthly["calendar_days"]
    )

    monthly["invoices_per_day"] = (
        monthly["purchase_invoices"]
        / monthly["calendar_days"]
    )

    monthly["month"] = monthly["month"].astype(str)

    return monthly


def summarize_target_drift(df):
    summary = (
        df.groupby("cutoff", as_index=False)
        .agg(
            customers=("customer_id", "size"),
            churn_rate=("churn", "mean"),
            median_spend=("spend_90d", "median"),
            mean_recency=("recency_days", "mean"),
            mean_frequency=("frequency_90d", "mean"),
            repeat_share=("is_repeat", "mean"),
        )
    )

    reference_rate = summary.loc[
        summary["cutoff"] == REFERENCE_CUTOFF,
        "churn_rate",
    ].iloc[0]

    summary["churn_rate_pct"] = (
        summary["churn_rate"] * 100
    )

    summary["churn_change_pp"] = (
        summary["churn_rate"] - reference_rate
    ) * 100

    summary["repeat_share_pct"] = (
        summary["repeat_share"] * 100
    )

    model_report = pd.read_csv(
        REPORT_DIR / "model_metrics.csv",
        parse_dates=["cutoff"],
    )

    logistic = model_report[
        model_report["model"] == "Logistic regression"
    ][["cutoff", "mean_prediction", "roc_auc", "brier_score"]]

    summary = summary.merge(
        logistic,
        on="cutoff",
        how="left",
        validate="one_to_one",
    )

    summary["predicted_churn_pct"] = (
        summary["mean_prediction"] * 100
    )

    summary["prediction_gap_pp"] = (
        summary["predicted_churn_pct"]
        - summary["churn_rate_pct"]
    )

    return summary


def validate_drift(reference, reference_bins):
    for feature in FEATURES:
        values = reference[feature]

        psi = population_stability_index(
            values,
            values,
            reference_bins[feature],
        )

        ks = ks_2samp(
            values,
            values,
            method="asymp",
        ).statistic

        # Identical populations should show zero drift.
        assert np.isclose(psi, 0, atol=1e-10)
        assert np.isclose(ks, 0, atol=1e-10)


def run_drift_analysis():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(
        PROCESSED_DIR / "backtest.parquet"
    )

    reference = df[
        df["cutoff"] == REFERENCE_CUTOFF
    ].copy()

    if reference.empty:
        raise ValueError("Initial training snapshot is missing.")

    print("Running statistical drift analysis...")
    print(f"Reference cutoff: {REFERENCE_CUTOFF.date()}")
    print(f"Reference customers: {len(reference):,}")

    # Freeze all bin boundaries using the first training population.
    reference_bins = {
        feature: make_bins(reference[feature])
        for feature in FEATURES
    }

    validate_drift(reference, reference_bins)

    windows = compare_windows(
        df,
        reference,
        reference_bins,
    )

    seasons = compare_seasons(
        df,
        reference_bins,
    )

    monthly = monthly_seasonality()

    target = summarize_target_drift(df)

    windows.to_csv(
        REPORT_DIR / "drift_windows.csv",
        index=False,
    )

    seasons.to_csv(
        REPORT_DIR / "drift_seasons.csv",
        index=False,
    )

    monthly.to_csv(
        REPORT_DIR / "monthly_seasonality.csv",
        index=False,
    )

    target.to_csv(
        REPORT_DIR / "target_drift.csv",
        index=False,
    )

    print("\n--- PSI ACROSS PREDICTION WINDOWS ---")

    psi_table = windows.pivot(
        index="feature_name",
        columns="comparison_cutoff",
        values="psi",
    )

    print(psi_table.round(4).to_string())

    print("\n--- KS STATISTIC ACROSS PREDICTION WINDOWS ---")

    ks_table = windows.pivot(
        index="feature_name",
        columns="comparison_cutoff",
        values="ks_statistic",
    )

    print(ks_table.round(4).to_string())

    print("\n--- LARGEST FEATURE SHIFTS ---")

    largest = windows.sort_values(
        "psi",
        ascending=False,
    ).head(10)

    print(
        largest[[
            "comparison_cutoff",
            "feature_name",
            "reference_median",
            "comparison_median",
            "psi",
            "ks_statistic",
            "drift_level",
        ]].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    for comparison in seasons["comparison"].unique():
        seasonal = seasons[
            seasons["comparison"] == comparison
        ].sort_values("psi", ascending=False)

        print(f"\n--- {comparison.upper()} VS REMAINING WINDOWS ---")

        print(
            seasonal[[
                "feature_name",
                "reference_mean",
                "comparison_mean",
                "psi",
                "ks_statistic",
                "drift_level",
            ]].to_string(index=False, float_format=lambda x: f"{x:.4f}")
        )

    print("\n--- OBSERVED CHURN AND MODEL DRIFT ---")

    print(
        target[[
            "cutoff",
            "customers",
            "churn_rate_pct",
            "churn_change_pp",
            "predicted_churn_pct",
            "prediction_gap_pp",
            "roc_auc",
            "brier_score",
        ]].to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )

    print("\n--- MONTHLY SEASONAL ACTIVITY ---")

    seasonal_summary = (
        monthly.groupby("season")
        .agg(
            months=("month", "size"),
            avg_monthly_customers=("purchasing_customers", "mean"),
            avg_monthly_invoices=("purchase_invoices", "mean"),
            avg_daily_revenue=("revenue_per_day", "mean"),
            avg_daily_invoices=("invoices_per_day", "mean"),
        )
    )

    print(seasonal_summary.round(2).to_string())

    q4_daily = seasonal_summary.loc["Q4", "avg_daily_revenue"]
    other_daily = seasonal_summary.loc["Non-Q4", "avg_daily_revenue"]

    difference = (q4_daily / other_daily - 1) * 100

    print(f"\nQ4 difference in average daily revenue: {difference:+.2f}%")

    print("\n--- DRIFT CLASSIFICATION COUNTS ---")
    print(windows["drift_level"].value_counts().to_string())

    print("\n--- VALIDATION ---")
    print("Identical populations returned zero PSI and KS.")
    print("All bin boundaries were fitted on the initial training snapshot.")
    print("All available evaluation windows were included.")

    print("\nDrift analysis reports saved successfully.")


if __name__ == "__main__":
    run_drift_analysis()