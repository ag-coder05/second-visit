from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

EXCEL_PATH = ROOT / "data" / "raw" / "online_retail_II.xlsx"
PARQUET_PATH = ROOT / "data" / "raw" / "transactions.parquet"


def load_transactions():
    if PARQUET_PATH.exists():
        print("Loading cached transactions...")
        return pd.read_parquet(PARQUET_PATH)

    print("Reading Excel workbook...")

    sheets = pd.read_excel(
        EXCEL_PATH,
        sheet_name=None,
        engine="openpyxl",
        dtype={
            "Invoice": "string",
            "StockCode": "string",
            "Description": "string",
            "Customer ID": "string",
            "Country": "string",
        },
    )

    frames = []

    for name, sheet in sheets.items():
        print(f"\nSheet: {name}")
        print(f"Rows: {len(sheet):,}")
        print(f"Columns: {sheet.columns.tolist()}")

        # Keep track of the original sheet to investigate overlap.
        sheet["source_sheet"] = name
        frames.append(sheet)

    df = pd.concat(frames, ignore_index=True)

    df.to_parquet(PARQUET_PATH, index=False)

    print("\nSaved raw transactions as Parquet.")

    return df


def explore_data(df):
    print("\n--- DATASET OVERVIEW ---")

    print(f"Total rows: {len(df):,}")
    print(f"Total columns: {df.shape[1]}")

    print("\n--- FIRST FIVE ROWS ---")
    print(df.head().to_string(index=False))

    print("\n--- DATA TYPES ---")
    print(df.dtypes)

    print("\n--- MISSING VALUES ---")

    missing = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_percent": (df.isna().mean() * 100).round(2),
    })

    print(missing)

    print("\n--- DATE RANGE ---")
    print("Earliest transaction:", df["InvoiceDate"].min())
    print("Latest transaction:", df["InvoiceDate"].max())

    print("\n--- DATE RANGE BY SHEET ---")

    print(
        df.groupby("source_sheet")["InvoiceDate"]
        .agg(["min", "max", "size"])
    )

    print("\n--- UNIQUE VALUES ---")
    print(f"Customers: {df['Customer ID'].nunique():,}")
    print(f"Invoices: {df['Invoice'].nunique():,}")
    print(f"Products: {df['StockCode'].nunique():,}")
    print(f"Countries: {df['Country'].nunique():,}")

    print("\n--- NUMERICAL SUMMARY ---")

    print(
        df[["Quantity", "Price"]]
        .describe(percentiles=[0.5, 0.9, 0.95, 0.99, 0.999])
        .round(3)
    )

    print("\n--- INITIAL QUALITY CHECKS ---")

    cancelled = df["Invoice"].str.upper().str.startswith(
        "C", na=False
    )

    negative_qty = df["Quantity"] < 0

    print(f"Missing customer IDs: {df['Customer ID'].isna().sum():,}")
    print(f"C-prefixed invoice rows: {cancelled.sum():,}")
    print(f"Negative quantities: {negative_qty.sum():,}")
    print(f"Both cancellation indicators: {(cancelled & negative_qty).sum():,}")
    print(f"Negative prices: {(df['Price'] < 0).sum():,}")
    print(f"Zero prices: {(df['Price'] == 0).sum():,}")
    print(f"Zero quantities: {(df['Quantity'] == 0).sum():,}")

    # Ignore sheet names when checking for repeated transaction lines.
    transaction_cols = df.columns.drop("source_sheet")

    duplicates = df.duplicated(subset=transaction_cols)

    print(f"Repeated transaction rows: {duplicates.sum():,}")

    countries = df.groupby("Customer ID")["Country"].nunique()

    print(f"Customers in multiple countries: {(countries > 1).sum():,}")

    print("\n--- RAW REVENUE CHECK ---")

    revenue = df["Quantity"] * df["Price"]

    print(f"Signed raw revenue (GBP): {revenue.sum():,.2f}")

    print("\n--- TOP 10 COUNTRIES BY ROW COUNT ---")
    print(df["Country"].value_counts().head(10))


if __name__ == "__main__":
    transactions = load_transactions()
    explore_data(transactions)