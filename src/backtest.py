from pathlib import Path

import pandas as pd

from src.features import (
    build_customer_features,
    get_wholesale_threshold,
    get_valid_purchases,
)
from src.returns import load_clean_transactions


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

HORIZON = pd.Timedelta(days=90)

CUTOFFS = [
    pd.Timestamp("2010-07-01"),
    pd.Timestamp("2010-10-01"),
    pd.Timestamp("2011-01-01"),
    pd.Timestamp("2011-04-01"),
    pd.Timestamp("2011-09-10"),
]


def validate_windows(cutoffs, last_transaction):
    if len(cutoffs) < 2:
        raise ValueError("At least two cutoffs are required.")

    for previous, current in zip(cutoffs, cutoffs[1:]):
        if previous + HORIZON > current:
            raise ValueError(
                f"Overlapping prediction windows: "
                f"{previous.date()} and {current.date()}"
            )

    if cutoffs[-1] + HORIZON > last_transaction:
        raise ValueError("The final outcome window is incomplete.")


def build_labels(transactions, cutoff, customer_ids):
    cutoff = pd.Timestamp(cutoff)
    horizon_end = cutoff + HORIZON

    # Only returns known by the end of the outcome window can affect labels.
    valid = get_valid_purchases(transactions, horizon_end)

    future_purchases = valid[
        (valid["invoice_date"] >= cutoff)
        & (valid["invoice_date"] < horizon_end)
    ]

    returning_customers = set(future_purchases["customer_id"])

    labels = pd.DataFrame({
        "customer_id": customer_ids,
    })

    labels["churn"] = (
        ~labels["customer_id"].isin(returning_customers)
    ).astype(int)

    return labels


def build_snapshot(transactions, cutoff, wholesale_threshold):
    cutoff = pd.Timestamp(cutoff)

    features = build_customer_features(
        transactions,
        cutoff,
        wholesale_threshold,
    )

    # Eligibility is decided before looking at future purchases.
    active = features[features["is_active"]].copy()

    labels = build_labels(
        transactions,
        cutoff,
        active["customer_id"].tolist(),
    )

    snapshot = active.merge(
        labels,
        on="customer_id",
        how="left",
        validate="one_to_one",
    )

    snapshot["horizon_end"] = cutoff + HORIZON

    if snapshot.empty:
        raise ValueError(f"No active customers for {cutoff.date()}")

    assert snapshot["customer_id"].is_unique
    assert snapshot["churn"].isin([0, 1]).all()
    assert snapshot["churn"].notna().all()
    assert (snapshot["last_purchase"] < cutoff).all()
    assert (snapshot["frequency_90d"] >= 1).all()

    return snapshot


def summarize_snapshot(snapshot):
    cutoff = snapshot["cutoff"].iloc[0]

    return {
        "cutoff": cutoff.date(),
        "horizon_end": (cutoff + HORIZON).date(),
        "active_customers": len(snapshot),
        "churned": int(snapshot["churn"].sum()),
        "returned": int((snapshot["churn"] == 0).sum()),
        "churn_rate_pct": round(snapshot["churn"].mean() * 100, 2),
        "single_buyers": int((~snapshot["is_repeat"]).sum()),
        "repeat_buyers": int(snapshot["is_repeat"].sum()),
        "wholesale_customers": int(snapshot["is_wholesale"].sum()),
        "mean_spend_90d": round(snapshot["spend_90d"].mean(), 2),
        "median_spend_90d": round(snapshot["spend_90d"].median(), 2),
    }


def build_backtest():
    transactions = load_clean_transactions()

    validate_windows(
        CUTOFFS,
        transactions["invoice_date"].max(),
    )

    print("Prediction windows validated.")

    threshold = get_wholesale_threshold(transactions)

    print(f"Frozen wholesale threshold: GBP {threshold:,.2f}")

    snapshots = []
    summaries = []

    for i, cutoff in enumerate(CUTOFFS, start=1):
        print(f"\n[{i}/{len(CUTOFFS)}] Building snapshot: {cutoff.date()}")

        snapshot = build_snapshot(
            transactions,
            cutoff,
            threshold,
        )

        summary = summarize_snapshot(snapshot)

        snapshots.append(snapshot)
        summaries.append(summary)

        print(f"Active customers: {summary['active_customers']:,}")
        print(f"Churned: {summary['churned']:,}")
        print(f"Returned: {summary['returned']:,}")
        print(f"Churn rate: {summary['churn_rate_pct']:.2f}%")

    backtest = pd.concat(snapshots, ignore_index=True)

    report = pd.DataFrame(summaries)

    assert not backtest.duplicated(
        subset=["customer_id", "cutoff"]
    ).any()

    assert len(backtest) == report["active_customers"].sum()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    backtest.to_parquet(
        PROCESSED_DIR / "backtest.parquet",
        index=False,
    )

    report.to_csv(
        REPORT_DIR / "backtest_summary.csv",
        index=False,
    )

    print("\n--- BACKTEST SUMMARY ---")
    print(report.to_string(index=False))

    print("\n--- VALIDATION ---")
    print(f"Total customer snapshots: {len(backtest):,}")
    print(f"Unique customers: {backtest['customer_id'].nunique():,}")
    print(f"Prediction windows: {backtest['cutoff'].nunique()}")
    print("No overlapping prediction horizons.")
    print("No duplicate customer-cutoff combinations.")

    print("\nSaved backtest dataset and summary.")

    return backtest


if __name__ == "__main__":
    build_backtest()