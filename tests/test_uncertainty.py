import numpy as np
import pandas as pd
import pytest

from src.policies import compare_policies

from src.uncertainty import (
    bootstrap_sample,
    build_heatmap,
    fixed_selection_break_even,
    grid_break_even,
    run_bootstrap,
    summarize_distribution,
)


@pytest.fixture
def customers():
    return pd.DataFrame({
        "customer_id": ["10001", "10002", "10003", "10004"],
        "recency_days": [80, 25, 40, 12],
        "churn_probability": [0.9, 0.5, 0.7, 0.3],
        "spend_90d": [100.0, 2000.0, 500.0, 1000.0],
        "churn": [1, 1, 0, 1],
    })


def test_bootstrap_preserves_population_size(customers):
    rng = np.random.default_rng(42)

    sample = bootstrap_sample(customers, rng)

    assert len(sample) == len(customers)
    assert sample["customer_id"].is_unique

    assert set(sample["original_customer_id"]).issubset(
        set(customers["customer_id"])
    )


def test_bootstrap_does_not_modify_original_data(customers):
    original = customers.copy(deep=True)

    rng = np.random.default_rng(42)

    bootstrap_sample(customers, rng)

    pd.testing.assert_frame_equal(customers, original)


def test_bootstrap_reproducibility(customers):
    first = run_bootstrap(
        customers,
        n_bootstraps=10,
        seed=42,
        show_progress=False,
    )

    second = run_bootstrap(
        customers,
        n_bootstraps=10,
        seed=42,
        show_progress=False,
    )

    pd.testing.assert_frame_equal(first, second)


def test_paired_differences(customers):
    draws = run_bootstrap(
        customers,
        n_bootstraps=10,
        show_progress=False,
    )

    assert np.allclose(
        draws["C_minus_A"],
        draws["C"] - draws["A"],
    )

    assert np.allclose(
        draws["C_minus_B"],
        draws["C"] - draws["B"],
    )

    assert np.allclose(
        draws["B_minus_A"],
        draws["B"] - draws["A"],
    )


def test_constant_profit_has_zero_width_interval():
    result = summarize_distribution([100] * 100)

    assert result["ci_lower"] == pytest.approx(100)
    assert result["ci_upper"] == pytest.approx(100)
    assert result["bootstrap_std"] == pytest.approx(0)
    assert result["positive_share_pct"] == pytest.approx(100)


def test_percentile_interval():
    values = np.arange(101, dtype=float)

    result = summarize_distribution(values)

    assert result["ci_lower"] == pytest.approx(2.5)
    assert result["ci_upper"] == pytest.approx(97.5)
    assert result["bootstrap_median"] == pytest.approx(50)


def test_negative_profit_share():
    result = summarize_distribution([-100, -50, 0, 25, 50])

    assert result["positive_share_pct"] == pytest.approx(40)
    assert result["negative_share_pct"] == pytest.approx(40)
    assert result["zero_share_pct"] == pytest.approx(20)


def test_default_heatmap_matches_campaign(customers):
    heatmap = build_heatmap(
        customers,
        save_rates=[25],
        margins=[30],
    )

    original, _ = compare_policies(customers)

    for policy in ["A", "B", "C"]:
        actual = heatmap.loc[
            heatmap["policy"] == policy,
            "net_profit",
        ].iloc[0]

        expected = original.loc[
            original["policy"] == policy,
            "net_profit",
        ].iloc[0]

        assert actual == pytest.approx(expected)


def test_zero_save_rate_means_no_value_contacts(customers):
    heatmap = build_heatmap(
        customers,
        save_rates=[0],
        margins=[30],
    )

    value = heatmap[heatmap["policy"] == "C"].iloc[0]

    assert value["contacts"] == 0
    assert value["net_profit"] == pytest.approx(0)
    assert value["outcome"] == "No contacts"


def test_zero_margin_meaningful_for_all_policies(customers):
    heatmap = build_heatmap(
        customers,
        save_rates=[25],
        margins=[0],
    )

    for policy in ["A", "B"]:
        result = heatmap[heatmap["policy"] == policy].iloc[0]

        assert result["net_profit"] == pytest.approx(
            -result["campaign_cost"]
        )


def test_known_break_even_rate():
    customers = pd.DataFrame({
        "customer_id": ["10001"],
        "recency_days": [30],
        "churn_probability": [0.8],
        "spend_90d": [1000.0],
        "churn": [1],
    })

    thresholds = fixed_selection_break_even(customers)

    value = thresholds[thresholds["policy"] == "C"].iloc[0]

    # 15 / (1000 * 0.30) = 5% save rate.
    assert value["break_even_save_rate_pct"] == pytest.approx(5)

    # 15 / (1000 * 0.25) = 6% margin.
    assert value["break_even_margin_pct"] == pytest.approx(6)


def test_grid_finds_first_profitable_setting():
    heatmap = pd.DataFrame({
        "policy": ["C", "C", "C", "C"],
        "margin_pct": [30, 30, 30, 30],
        "save_rate_pct": [0, 5, 10, 15],
        "net_profit": [0, -20, 0, 50],
    })

    result = grid_break_even(heatmap)

    assert result.iloc[0][
        "first_profitable_save_rate_pct"
    ] == 15