from pathlib import Path

import pandas as pd

from src.backtest import CUTOFFS
from src.returns import load_clean_transactions, match_returns


ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = ROOT / "reports"
PROCESSED_DIR = ROOT / "data" / "processed"


def recent_order_counts(purchases, cutoff, customer_ids):
    start = cutoff - pd.Timedelta(days=90)

    valid = purchases[
        (purchases["invoice_date"] >= start)
        & (purchases["invoice_date"] < cutoff)
        & (purchases["remaining_quantity"] > 0)
    ]

    return (
        valid.groupby("customer_id")["invoice"]
        .nunique()
        .reindex(customer_ids, fill_value=0)
    )


def audit_late_returns():
    transactions = load_clean_transactions()

    snapshots = pd.read_parquet(
        PROCESSED_DIR / "backtest.parquet"
    )

    end = (
        transactions["invoice_date"].max()
        + pd.Timedelta(days=1)
    )

    # Full-history matching is used only for retrospective auditing.
    final_purchases, matches, _ = match_returns(
        transactions,
        end,
    )

    rows = []

    for cutoff in CUTOFFS:
        active = snapshots[
            snapshots["cutoff"] == cutoff
        ]

        customer_ids = active["customer_id"]

        historical_purchases, _, _ = match_returns(
            transactions,
            cutoff,
        )

        original_counts = recent_order_counts(
            historical_purchases,
            cutoff,
            customer_ids,
        )

        retrospective_counts = recent_order_counts(
            final_purchases,
            cutoff,
            customer_ids,
        )

        assert (
            original_counts.to_numpy()
            == active["frequency_90d"].to_numpy()
        ).all()

        assert (
            retrospective_counts <= original_counts
        ).all()

        late_matches = matches[
            (matches["purchase_date"] < cutoff)
            & (
                matches["purchase_date"]
                >= cutoff - pd.Timedelta(days=90)
            )
            & (matches["return_date"] >= cutoff)
            & matches["customer_id"].isin(customer_ids)
        ]

        rows.append({
            "cutoff": cutoff.date(),
            "active_customers": len(active),
            "customers_with_later_returns": (
                late_matches["customer_id"].nunique()
            ),
            "fully_reversed_invoices": int(
                (original_counts - retrospective_counts).sum()
            ),
            "customers_with_reversed_orders": int(
                (original_counts > retrospective_counts).sum()
            ),
            "customers_losing_eligibility": int(
                (retrospective_counts == 0).sum()
            ),
        })

    report = pd.DataFrame(rows)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report.to_csv(
        REPORT_DIR / "late_returns.csv",
        index=False,
    )

    print(report.to_string(index=False))

    print("\nRetrospective cancellation audit complete.")
    print("Historical training features remain unchanged.")


if __name__ == "__main__":
    audit_late_returns()