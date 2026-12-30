import pandas as pd

from src.explore import load_transactions


def investigate_overlap(df):
    print("\n--- WORKSHEET OVERLAP ---")

    first = df[df["source_sheet"] == "Year 2009-2010"]
    second = df[df["source_sheet"] == "Year 2010-2011"]

    start = second["InvoiceDate"].min()
    end = first["InvoiceDate"].max()

    first = first[first["InvoiceDate"].between(start, end)]
    second = second[second["InvoiceDate"].between(start, end)]

    print(f"Overlap starts: {start}")
    print(f"Overlap ends: {end}")

    print(f"First sheet rows: {len(first):,}")
    print(f"Second sheet rows: {len(second):,}")

    keys = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    ]

    # Match repeated lines one-to-one across the two sheets.
    first = first.copy()
    second = second.copy()

    first["occurrence"] = first.groupby(
        keys, dropna=False
    ).cumcount()

    second["occurrence"] = second.groupby(
        keys, dropna=False
    ).cumcount()

    matches = first.merge(
        second,
        on=keys + ["occurrence"],
        how="inner",
        validate="one_to_one",
    )

    revenue = (matches["Quantity"] * matches["Price"]).sum()

    print(f"Matching transaction rows: {len(matches):,}")
    print(f"Matching signed revenue: GBP {revenue:,.2f}")

    print(f"Unmatched first sheet rows: {len(first) - len(matches):,}")
    print(f"Unmatched second sheet rows: {len(second) - len(matches):,}")


def investigate_cancellations(df):
    print("\n--- CANCELLATION PATTERNS ---")

    cancelled = df["Invoice"].str.upper().str.startswith(
        "C", na=False
    )

    negative = df["Quantity"] < 0

    print("\nNegative quantities without C prefix:")

    unusual = df[negative & ~cancelled]

    print(f"Rows: {len(unusual):,}")
    print(f"Missing customer IDs: {unusual['Customer ID'].isna().sum():,}")

    print("\nMost common descriptions:")

    print(
        unusual["Description"]
        .value_counts(dropna=False)
        .head(15)
    )

    print("\nC-prefixed invoices with positive quantities:")

    print(df[cancelled & ~negative].to_string(index=False))


def investigate_prices(df):
    print("\n--- NEGATIVE PRICES ---")

    print(df[df["Price"] < 0].to_string(index=False))

    print("\n--- ZERO PRICES ---")

    free = df[df["Price"] == 0]

    print(f"Total rows: {len(free):,}")
    print(f"Known customers: {free['Customer ID'].notna().sum():,}")

    print("\nMost common descriptions:")

    print(
        free["Description"]
        .value_counts(dropna=False)
        .head(10)
    )


def investigate_large_orders(df):
    print("\n--- EXTREME QUANTITIES ---")

    columns = [
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "Price",
        "Customer ID",
        "InvoiceDate",
    ]

    extreme = df[df["Quantity"].abs() >= 10000]

    print(
        extreme[columns]
        .sort_values("InvoiceDate")
        .to_string(index=False)
    )


def investigate_anonymous_sales(df):
    print("\n--- ANONYMOUS TRANSACTIONS ---")

    anonymous = df[df["Customer ID"].isna()]

    anonymous_revenue = (
        anonymous["Quantity"] * anonymous["Price"]
    ).sum()

    total_revenue = (df["Quantity"] * df["Price"]).sum()

    share = anonymous_revenue / total_revenue * 100

    print(f"Anonymous rows: {len(anonymous):,}")
    print(f"Signed revenue: GBP {anonymous_revenue:,.2f}")
    print(f"Share of raw signed revenue: {share:.2f}%")


def investigate_seasonality(df):
    print("\n--- MONTHLY TRANSACTION PATTERNS ---")

    monthly = df.assign(
        month=df["InvoiceDate"].dt.to_period("M"),
        revenue=df["Quantity"] * df["Price"],
    )

    summary = monthly.groupby("month").agg(
        rows=("Invoice", "size"),
        invoices=("Invoice", "nunique"),
        customers=("Customer ID", "nunique"),
        revenue=("revenue", "sum"),
    )

    print(summary.round(2))


if __name__ == "__main__":
    transactions = load_transactions()

    investigate_overlap(transactions)
    investigate_cancellations(transactions)
    investigate_prices(transactions)
    investigate_large_orders(transactions)
    investigate_anonymous_sales(transactions)
    investigate_seasonality(transactions)
    