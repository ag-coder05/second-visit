from pathlib import Path

import pandas as pd

from src.clean import MONEY_SCALE
from src.returns import load_clean_transactions, match_returns


ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports"

FIRST_CUTOFF = pd.Timestamp("2010-07-01")
def get_valid_purchases(transactions, cutoff):
    purchases, _, _ = match_returns(transactions, cutoff)

    # Fully reversed purchases shouldn't count as customer activity.
    valid = purchases[purchases["remaining_quantity"] > 0].copy()

    valid["remaining_value"] = (
        valid["remaining_units"] / MONEY_SCALE
    )

    return valid


def aggregate_orders(purchases):
    orders = (
        purchases.groupby(
            ["customer_id", "invoice"],
            as_index=False,
        )
        .agg(
            invoice_date=("invoice_date", "max"),
            order_value=("remaining_value", "sum"),
            country=("country", "last"),
        )
    )

    return orders
def get_wholesale_threshold(transactions):
    purchases = get_valid_purchases(
        transactions,
        FIRST_CUTOFF,
    )

    orders = aggregate_orders(purchases)

    start = FIRST_CUTOFF - pd.Timedelta(days=180)

    training_orders = orders[
        orders["invoice_date"] >= start
    ]

    threshold = training_orders["order_value"].quantile(0.99)

    return float(threshold)


def calculate_spending(history, cutoff, days):
    start = cutoff - pd.Timedelta(days=days)

    window = history[history["invoice_date"] >= start]

    spending = (
        window.groupby("customer_id")["revenue_units"]
        .sum()
        .div(MONEY_SCALE)
    )

    return spending

def build_customer_features(transactions, cutoff, wholesale_threshold):
    cutoff = pd.Timestamp(cutoff)

    if cutoff < FIRST_CUTOFF:
        raise ValueError("Cutoff precedes the wholesale training period.")

    history = transactions[
        transactions["invoice_date"] < cutoff
    ].copy()

    valid = get_valid_purchases(history, cutoff)

    orders = aggregate_orders(valid)

    start_90 = cutoff - pd.Timedelta(days=90)
    start_180 = cutoff - pd.Timedelta(days=180)

    orders_90 = orders[orders["invoice_date"] >= start_90]
    orders_180 = orders[orders["invoice_date"] >= start_180]

    purchases_180 = valid[
        valid["invoice_date"] >= start_180
    ]

    # Start with every identified customer observed before the cutoff.
    customers = pd.DataFrame(
        index=pd.Index(
            sorted(history["customer_id"].unique()),
            name="customer_id",
        )
    )

    first_purchase = orders.groupby("customer_id")["invoice_date"].min()
    last_purchase = orders.groupby("customer_id")["invoice_date"].max()

    customers["first_purchase"] = first_purchase
    customers["last_purchase"] = last_purchase

    customers["recency_days"] = (
        cutoff - customers["last_purchase"]
    ).dt.days

    customers["tenure_days"] = (
        cutoff - customers["first_purchase"]
    ).dt.days

    customers["frequency_90d"] = (
        orders_90.groupby("customer_id").size()
    )

    customers["frequency_180d"] = (
        orders_180.groupby("customer_id").size()
    )

    customers["net_spend_90d"] = calculate_spending(
        history, cutoff, 90
    )

    customers["spend_180d"] = calculate_spending(
        history, cutoff, 180
    )

    customers["avg_order_value"] = (
        orders_180.groupby("customer_id")["order_value"].mean()
    )

    customers["largest_order"] = (
        orders_180.groupby("customer_id")["order_value"].max()
    )

    customers["unique_products"] = (
        purchases_180.groupby("customer_id")["stock_code"].nunique()
    )

    recent = history[history["invoice_date"] >= start_180]

    sales = recent[~recent["is_cancellation"]]
    returns = recent[recent["is_cancellation"]]

    gross = sales.groupby("customer_id")["revenue_units"].sum()
    credits = -returns.groupby("customer_id")["revenue_units"].sum()

    customers["return_rate"] = credits.div(gross.where(gross > 0))

    customers["has_returns"] = customers.index.isin(credits.index)

    # Use the latest valid order to resolve country changes.
    latest = (
        orders.sort_values(
            ["invoice_date", "invoice"],
            kind="stable",
        )
        .drop_duplicates("customer_id", keep="last")
        .set_index("customer_id")
    )

    customers["country"] = latest["country"]

    country_count = (
        valid.groupby("customer_id")["country"].nunique()
    )

    customers["multi_country"] = (
        country_count.reindex(customers.index, fill_value=0) > 1
    )

    customers["country"] = customers["country"].fillna("Unknown")

    customers["is_uk"] = customers["country"].eq("United Kingdom")
    count_columns = [
        "frequency_90d",
        "frequency_180d",
        "unique_products",
    ]

    customers[count_columns] = (
        customers[count_columns].fillna(0).astype(int)
    )

    value_columns = [
        "net_spend_90d",
        "spend_180d",
        "avg_order_value",
        "largest_order",
    ]

    customers[value_columns] = (
        customers[value_columns].fillna(0)
    )

    # Keep the signed value for auditing, but don't predict negative sales.
    customers["spend_90d"] = customers["net_spend_90d"].clip(lower=0)

    customers.loc[
        ~customers["has_returns"],
        "return_rate",
    ] = 0.0

    customers["is_active"] = customers["frequency_90d"] >= 1

    customers["is_repeat"] = customers["frequency_180d"] >= 2

    customers["is_wholesale"] = (
        customers["largest_order"] >= wholesale_threshold
    )

    customers["is_q4"] = cutoff.month in [10, 11, 12]

    customers["cutoff"] = cutoff

    customers = customers.reset_index()

    assert customers["customer_id"].is_unique

    assert (customers["spend_90d"] >= 0).all()

    assert (
        customers["frequency_90d"]
        <= customers["frequency_180d"]
    ).all()

    assert (
        customers["last_purchase"].dropna() < cutoff
    ).all()

    return customers
def print_customer_summary(customers):
    active = customers[customers["is_active"]]

    print("\n--- CUSTOMER TABLE ---")

    print(f"Total customers: {len(customers):,}")
    print(f"Active customers: {len(active):,}")
    print(f"Inactive customers: {len(customers) - len(active):,}")

    print(f"Unique customer IDs: {customers['customer_id'].nunique():,}")

    print("\n--- ACTIVE CUSTOMER SEGMENTS ---")

    print(f"Repeat buyers: {active['is_repeat'].sum():,}")
    print(f"Single-order buyers: {(~active['is_repeat']).sum():,}")

    print(f"Wholesale proxy: {active['is_wholesale'].sum():,}")
    print(f"UK customers: {active['is_uk'].sum():,}")

    print(
        f"International customers: "
        f"{((~active['is_uk']) & (active['country'] != 'Unknown')).sum():,}"
    )

    print(f"Multiple countries: {active['multi_country'].sum():,}")

    print("\n--- ACTIVE CUSTOMER FEATURES ---")

    columns = [
        "recency_days",
        "frequency_90d",
        "frequency_180d",
        "spend_90d",
        "spend_180d",
        "avg_order_value",
        "return_rate",
        "largest_order",
    ]

    print(
        active[columns]
        .describe(percentiles=[0.5, 0.9, 0.95, 0.99])
        .round(2)
        .T
        .to_string()
    )

    print("\n--- DATA CHECKS ---")

    print(f"Duplicate customer IDs: {customers['customer_id'].duplicated().sum()}")

    print(
        f"Active customers with negative net spend: "
        f"{(active['net_spend_90d'] < 0).sum():,}"
    )

    print("\nMissing values among active customers:")

    print(active.isna().sum())

    print("\nCustomer table validation passed.")

if __name__ == "__main__":
    transactions = load_clean_transactions()

    print("Estimating wholesale threshold from training history...")

    threshold = get_wholesale_threshold(transactions)

    print(f"Wholesale threshold: GBP {threshold:,.2f}")

    # Full-history customer table for Part A.
    # Historical modelling snapshots will use earlier cutoffs.
    cutoff = pd.Timestamp("2011-12-10")

    print(f"\nBuilding customer table as of {cutoff.date()}...")

    customers = build_customer_features(
        transactions,
        cutoff,
        threshold,
    )

    print_customer_summary(customers)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    customers.to_parquet(
        PROCESSED_DIR / "customers.parquet",
        index=False,
    )

    customers.to_csv(
        PROCESSED_DIR / "customers.csv",
        index=False,
    )

        # Include the final customer table in the submission outputs.
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    customers.to_csv(
        results_dir / "customers.csv",
        index=False,
    )

    summary = pd.DataFrame([{
        "cutoff": cutoff.date(),
        "total_customers": len(customers),
        "active_customers": int(customers["is_active"].sum()),
        "wholesale_threshold_gbp": round(threshold, 2),
        "multiple_country_customers": int(customers["multi_country"].sum()),
        "customers_without_valid_purchases": int(
            customers["last_purchase"].isna().sum()
        ),
    }])

    summary.to_csv(
        REPORT_DIR / "customer_summary.csv",
        index=False,
    )

    print("\nSaved customer table and summary.")