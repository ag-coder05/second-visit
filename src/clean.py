from pathlib import Path

import numpy as np
import pandas as pd

from src.explore import load_transactions


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

# Some unit prices have more than two decimal places.
MONEY_SCALE = 10_000
def prepare_transactions(df):
    df = df.copy()

    df = df.rename(columns={
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": "customer_id",
        "Country": "country",
    })

    scaled_price = df["price"] * MONEY_SCALE

    if not np.allclose(
        scaled_price,
        scaled_price.round(),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Some prices need more decimal precision.")

    df["price_units"] = scaled_price.round().astype("int64")

    df["revenue_units"] = df["quantity"] * df["price_units"]

    df["is_cancellation"] = (
        df["invoice"].str.upper().str.startswith("C", na=False)
        | (df["quantity"] < 0)
    )

    return df
def find_overlap(df):
    first = df[df["source_sheet"] == "Year 2009-2010"]
    second = df[df["source_sheet"] == "Year 2010-2011"]

    if first.empty or second.empty:
        raise ValueError("Expected both original worksheets.")

    start = second["invoice_date"].min()
    end = first["invoice_date"].max()

    first = first[first["invoice_date"].between(start, end)].copy()
    second = second[second["invoice_date"].between(start, end)].copy()

    keys = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price_units",
        "customer_id",
        "country",
    ]

    # Preserve repeated lines within an invoice.
    first["occurrence"] = first.groupby(
        keys, dropna=False
    ).cumcount()

    second["occurrence"] = second.groupby(
        keys, dropna=False
    ).cumcount()

    second["original_index"] = second.index

    matches = second.merge(
        first[keys + ["occurrence"]],
        on=keys + ["occurrence"],
        how="inner",
        validate="one_to_one",
    )

    print(f"Verified overlap rows: {len(matches):,}")

    return df.index.isin(matches["original_index"])
def classify_transactions(df):
    df = df.copy()

    overlap = find_overlap(df)

    conditions = [
        overlap,
        df["price"] < 0,
        df["price"] == 0,
        df["customer_id"].isna(),
    ]

    reasons = [
        "worksheet_overlap",
        "negative_price",
        "zero_price",
        "missing_customer_id",
    ]

    df["status"] = np.select(
        conditions,
        reasons,
        default="retained",
    )

    return df
def build_quality_report(df):
    report = (
        df.groupby("status", as_index=False)
        .agg(
            rows=("invoice", "size"),
            revenue_units=("revenue_units", "sum"),
        )
    )

    total_rows = len(df)
    total_revenue = df["revenue_units"].sum()

    retained = df[df["status"] == "retained"]
    excluded = df[df["status"] != "retained"]

    # Every input row and monetary unit must be accounted for.
    assert report["rows"].sum() == total_rows
    assert report["revenue_units"].sum() == total_revenue

    assert len(retained) + len(excluded) == total_rows

    assert (
        retained["revenue_units"].sum()
        + excluded["revenue_units"].sum()
        == total_revenue
    )

    total = pd.DataFrame({
        "status": ["raw_total"],
        "rows": [total_rows],
        "revenue_units": [total_revenue],
    })

    report = pd.concat([total, report], ignore_index=True)

    report["revenue_gbp"] = (
        report["revenue_units"] / MONEY_SCALE
    ).round(4)

    report["row_percent"] = (
        report["rows"] / total_rows * 100
    ).round(2)

    report = report[
        ["status", "rows", "row_percent",
         "revenue_gbp", "revenue_units"]
    ]

    return report
def clean_transactions():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw transactions...")
    raw = load_transactions()

    print("Preparing transaction fields...")
    df = prepare_transactions(raw)

    print("Checking data quality...")
    df = classify_transactions(df)

    report = build_quality_report(df)

    print("\n--- DATA QUALITY REPORT ---")
    print(report.to_string(index=False))

    report.to_csv(
        REPORT_DIR / "data_quality.csv",
        index=False,
    )

    clean = df[df["status"] == "retained"].copy()

    clean = clean.drop(columns=["status"])

    clean = clean.sort_values(
        "invoice_date",
        kind="stable",
    ).reset_index(drop=True)

    assert clean["customer_id"].notna().all()
    assert (clean["price"] > 0).all()

    clean.to_parquet(
        PROCESSED_DIR / "transactions.parquet",
        index=False,
    )

    revenue = clean["revenue_units"].sum() / MONEY_SCALE

    print("\n--- CLEAN TRANSACTIONS ---")
    print(f"Rows: {len(clean):,}")
    print(f"Customers: {clean['customer_id'].nunique():,}")
    print(f"Invoices: {clean['invoice'].nunique():,}")
    print(f"Cancellation rows: {clean['is_cancellation'].sum():,}")
    print(f"Signed customer revenue: GBP {revenue:,.2f}")

    print("\nRow reconciliation passed.")
    print("Revenue reconciliation passed.")

    return clean


if __name__ == "__main__":
    clean_transactions()