from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.backtest import (
    CUTOFFS,
    HORIZON,
    build_labels,
    validate_windows,
)
from src.clean import MONEY_SCALE
from src.features import (
    build_customer_features,
    get_wholesale_threshold,
)
from src.returns import match_returns


ROOT = Path(__file__).resolve().parents[1]

CUTOFF = pd.Timestamp("2011-01-01")


def transaction(
    invoice,
    date,
    quantity,
    price=10,
    customer="10001",
    product="MUG",
    country="United Kingdom",
):
    """Create a small transaction with a known expected outcome."""

    price_units = round(price * MONEY_SCALE)

    return {
        "invoice": invoice,
        "invoice_date": pd.Timestamp(date),
        "customer_id": customer,
        "stock_code": product,
        "country": country,
        "quantity": quantity,
        "price_units": price_units,
        "revenue_units": quantity * price_units,
        "is_cancellation": invoice.startswith("C") or quantity < 0,
    }


@pytest.fixture
def history():
    return pd.DataFrame([
        transaction("1001", "2010-11-10", 5),
        transaction("1002", "2010-12-15", 10),
        transaction(
            "1003",
            "2010-12-20",
            3,
            customer="10002",
        ),
    ])


def test_future_transactions_do_not_change_features(history):
    future = pd.DataFrame([
        transaction(
            "2001",
            "2011-01-10",
            1000,
            price=100,
            country="France",
        ),
        transaction(
            "2002",
            "2011-02-01",
            4,
            customer="99999",
        ),
    ])

    complete = pd.concat([history, future], ignore_index=True)

    original = build_customer_features(history, CUTOFF, 3000)
    updated = build_customer_features(complete, CUTOFF, 3000)

    assert_frame_equal(original, updated)


def test_late_cancellation_does_not_change_history(history):
    refund = pd.DataFrame([
        transaction("C1002", "2011-01-05", -10),
    ])

    complete = pd.concat([history, refund], ignore_index=True)

    before = build_customer_features(history, CUTOFF, 3000)
    after = build_customer_features(complete, CUTOFF, 3000)

    assert_frame_equal(before, after)

    customer = after[after["customer_id"] == "10001"].iloc[0]

    assert customer["spend_90d"] == 150
    assert customer["frequency_90d"] == 2

    # The refund should affect a later snapshot.
    later = build_customer_features(
        complete,
        pd.Timestamp("2011-01-10"),
        3000,
    )

    customer = later[later["customer_id"] == "10001"].iloc[0]

    assert customer["spend_90d"] == 50
    assert customer["frequency_90d"] == 1


def test_partial_return():
    transactions = pd.DataFrame([
        transaction("1001", "2010-12-01", 10),
        transaction("C1001", "2010-12-10", -3),
    ])

    purchases, matches, unmatched = match_returns(
        transactions,
        CUTOFF,
    )

    assert purchases.iloc[0]["remaining_quantity"] == 7
    assert matches.iloc[0]["matched_quantity"] == 3
    assert unmatched.empty

    assert purchases.iloc[0]["remaining_units"] == 70 * MONEY_SCALE


def test_purchase_at_cutoff_belongs_to_outcome(history):
    purchase = pd.DataFrame([
        transaction("2001", CUTOFF, 5),
    ])

    complete = pd.concat([history, purchase], ignore_index=True)

    before = build_customer_features(history, CUTOFF, 3000)
    after = build_customer_features(complete, CUTOFF, 3000)

    assert_frame_equal(before, after)

    labels = build_labels(complete, CUTOFF, ["10001"])

    assert labels.iloc[0]["churn"] == 0


def test_purchase_at_horizon_end_is_excluded(history):
    purchase = pd.DataFrame([
        transaction("2001", CUTOFF + HORIZON, 5),
    ])

    complete = pd.concat([history, purchase], ignore_index=True)

    labels = build_labels(complete, CUTOFF, ["10001"])

    assert labels.iloc[0]["churn"] == 1


def test_refund_after_horizon_does_not_change_label(history):
    events = pd.DataFrame([
        transaction("2001", "2011-01-10", 5),
        transaction("C2001", "2011-04-05", -5),
    ])

    complete = pd.concat([history, events], ignore_index=True)

    labels = build_labels(complete, CUTOFF, ["10001"])

    assert labels.iloc[0]["churn"] == 0


def test_overlapping_windows_are_rejected():
    invalid_cutoffs = [
        pd.Timestamp("2010-07-01"),
        pd.Timestamp("2010-08-01"),
    ]

    with pytest.raises(ValueError, match="Overlapping"):
        validate_windows(
            invalid_cutoffs,
            pd.Timestamp("2011-12-09"),
        )


def test_wholesale_threshold_uses_training_history():
    training = pd.DataFrame([
        transaction("1001", "2010-03-01", 5),
        transaction("1002", "2010-04-01", 20),
        transaction("1003", "2010-05-01", 10),
    ])

    future = pd.DataFrame([
        transaction("2001", "2011-03-01", 100000),
    ])

    complete = pd.concat([training, future], ignore_index=True)

    original = get_wholesale_threshold(training)
    updated = get_wholesale_threshold(complete)

    assert original == updated


def test_saved_backtest_snapshots():
    path = ROOT / "data" / "processed" / "backtest.parquet"

    if not path.exists():
        pytest.skip("Run python -m src.backtest first.")

    df = pd.read_parquet(path)

    assert not df.empty

    assert df["cutoff"].nunique() == len(CUTOFFS)

    assert set(df["cutoff"]) == set(CUTOFFS)

    assert not df.duplicated(
        subset=["customer_id", "cutoff"]
    ).any()

    assert (df["last_purchase"] < df["cutoff"]).all()

    assert (
        df["horizon_end"] == df["cutoff"] + HORIZON
    ).all()

    assert (df["frequency_90d"] >= 1).all()

    assert df["is_active"].all()

    assert df["churn"].isin([0, 1]).all()

    assert df["churn"].notna().all()