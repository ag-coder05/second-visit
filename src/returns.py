from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean import MONEY_SCALE


ROOT = Path(__file__).resolve().parents[1]

TRANSACTIONS = ROOT / "data" / "processed" / "transactions.parquet"
REPORT_DIR = ROOT / "reports"


def load_clean_transactions():
    return pd.read_parquet(TRANSACTIONS)

def match_returns(df, cutoff):
    cutoff = pd.Timestamp(cutoff)

    # A future refund must not change an earlier snapshot.
    history = df[df["invoice_date"] < cutoff].copy()

    history = history.sort_values(
        "invoice_date",
        kind="stable",
    ).reset_index(drop=True)

    if (history["is_cancellation"] & (history["quantity"] >= 0)).any():
        raise ValueError("Unexpected non-negative cancellation.")

    remaining = np.zeros(len(history), dtype="int64")

    open_purchases = defaultdict(list)
    matches = []
    unmatched = []

    columns = [
        "customer_id",
        "stock_code",
        "price_units",
        "quantity",
        "is_cancellation",
        "invoice_date",
        "invoice",
    ]

    events = history[columns].itertuples(index=False, name=None)

    for i, event in enumerate(events):
        customer, product, price, qty, cancelled, date, invoice = event

        key = (customer, product, price)

        if not cancelled:
            remaining[i] = qty
            open_purchases[key].append(i)
            continue

        to_return = abs(qty)
        purchases = open_purchases.get(key, [])

        while to_return > 0 and purchases:
            purchase_idx = purchases[-1]

            matched_qty = min(to_return, remaining[purchase_idx])

            remaining[purchase_idx] -= matched_qty
            to_return -= matched_qty

            purchase_date = history.at[purchase_idx, "invoice_date"]

            matches.append({
                "customer_id": customer,
                "stock_code": product,
                "purchase_invoice": history.at[purchase_idx, "invoice"],
                "return_invoice": invoice,
                "purchase_date": purchase_date,
                "return_date": date,
                "matched_quantity": matched_qty,
                "matched_units": int(matched_qty) * int(price),
                "days_to_return": (date - purchase_date).days,
            })

            if remaining[purchase_idx] == 0:
                purchases.pop()

        if to_return > 0:
            unmatched.append({
                "customer_id": customer,
                "stock_code": product,
                "return_invoice": invoice,
                "return_date": date,
                "unmatched_quantity": to_return,
                "unmatched_units": int(to_return) * int(price),
            })

    history["remaining_quantity"] = remaining

    purchases = history[~history["is_cancellation"]].copy()

    purchases["remaining_units"] = (
        purchases["remaining_quantity"] * purchases["price_units"]
    )

    return purchases, pd.DataFrame(matches), pd.DataFrame(unmatched)

def audit_returns(df, purchases, matches, unmatched):
    sales = df[~df["is_cancellation"]]
    returns = df[df["is_cancellation"]]

    gross_units = int(sales["revenue_units"].sum())
    return_units = -int(returns["revenue_units"].sum())

    matched_units = (
        int(matches["matched_units"].sum())
        if not matches.empty else 0
    )

    unmatched_units = (
        int(unmatched["unmatched_units"].sum())
        if not unmatched.empty else 0
    )

    remaining_units = int(purchases["remaining_units"].sum())

    fully_returned = purchases["remaining_quantity"] == 0

    partially_returned = (
        (purchases["remaining_quantity"] > 0)
        & (purchases["remaining_quantity"] < purchases["quantity"])
    )

    assert matched_units + unmatched_units == return_units

    assert gross_units - matched_units == remaining_units

    assert (
        remaining_units - unmatched_units
        == int(df["revenue_units"].sum())
    )

    assert (purchases["remaining_quantity"] >= 0).all()

    print("\n--- RETURN MATCHING AUDIT ---")

    print(f"Purchase lines: {len(sales):,}")
    print(f"Cancellation lines: {len(returns):,}")
    print(f"Fully reversed purchase lines: {fully_returned.sum():,}")
    print(f"Partially reversed purchase lines: {partially_returned.sum():,}")

    print(f"Unmatched return lines: {len(unmatched):,}")

    print(f"\nGross purchases: GBP {gross_units / MONEY_SCALE:,.2f}")
    print(f"Total returns: GBP {return_units / MONEY_SCALE:,.2f}")
    print(f"Matched returns: GBP {matched_units / MONEY_SCALE:,.2f}")
    print(f"Unmatched returns: GBP {unmatched_units / MONEY_SCALE:,.2f}")
    print(f"Remaining purchase value: GBP {remaining_units / MONEY_SCALE:,.2f}")

    if return_units > 0:
        match_rate = matched_units / return_units * 100
        print(f"Return value matched: {match_rate:.2f}%")

    if not matches.empty:
        print("\n--- RETURN DELAY IN DAYS ---")

        print(
            matches["days_to_return"]
            .describe(percentiles=[0.5, 0.9, 0.95, 0.99])
            .round(2)
        )

        late = matches["days_to_return"] > 30

        print(f"\nMatches after 30 days: {late.sum():,}")

    print("\nReturn reconciliation passed.")

    report = pd.DataFrame([{
        "purchase_lines": len(sales),
        "cancellation_lines": len(returns),
        "fully_reversed_lines": int(fully_returned.sum()),
        "partially_reversed_lines": int(partially_returned.sum()),
        "unmatched_return_lines": len(unmatched),
        "gross_purchases_gbp": gross_units / MONEY_SCALE,
        "total_returns_gbp": return_units / MONEY_SCALE,
        "matched_returns_gbp": matched_units / MONEY_SCALE,
        "unmatched_returns_gbp": unmatched_units / MONEY_SCALE,
        "remaining_purchase_gbp": remaining_units / MONEY_SCALE,
    }])

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report.to_csv(
        REPORT_DIR / "return_audit.csv",
        index=False,
    )

if __name__ == "__main__":
    transactions = load_clean_transactions()

    # Use the complete dataset only for this descriptive audit.
    cutoff = transactions["invoice_date"].max() + pd.Timedelta(days=1)

    print("Matching purchases and cancellations...")

    purchases, matches, unmatched = match_returns(
        transactions,
        cutoff,
    )

    audit_returns(
        transactions,
        purchases,
        matches,
        unmatched,
    )