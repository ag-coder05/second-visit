from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


@st.cache_data(show_spinner=False)
def read_slice_report(path, modified_time):
    return pd.read_csv(path, parse_dates=["cutoff"])


def load_report(filename):
    path = REPORT_DIR / filename

    return read_slice_report(
        path,
        path.stat().st_mtime_ns,
    )


def money(value):
    if pd.isna(value):
        return "—"

    if value < 0:
        return f"−${abs(value):,.2f}"

    return f"${value:,.2f}"


def percent(value):
    if pd.isna(value):
        return "—"

    return f"{value:.2f}%"


def render_segment_cards(data):
    columns = st.columns(len(data), gap="medium")

    for column, row in zip(columns, data.itertuples(index=False)):
        with column:
            profit_class = (
                "sv-positive"
                if row.net_profit >= 0
                else "sv-negative"
            )

            st.html(
                f"""
                <div class="sv-customer"
                     style="padding: 20px; margin-top: 4px;">

                    <div class="sv-eyebrow">
                        {escape(row.segment)}
                    </div>

                    <div class="sv-stat {profit_class}">
                        {money(row.net_profit)}
                    </div>

                    <div class="sv-stat-label">
                        Simulated net profit
                    </div>

                    <div style="
                        margin-top: 18px;
                        padding-top: 14px;
                        border-top: 1px solid #dddcd3;
                        line-height: 1.9;
                        font-size: 14px;
                        color: #586861;
                    ">
                        <strong>{int(row.customers):,}</strong>
                        eligible customers<br>

                        <strong>{int(row.contacts):,}</strong>
                        contacted ({row.target_rate_pct:.1f}%)<br>

                        <strong>{percent(row.roi_pct)}</strong>
                        return on investment<br>

                        <strong>{row.churn_rate_pct:.1f}%</strong>
                        observed churn<br>

                        <strong>{row.predicted_risk_pct:.1f}%</strong>
                        predicted churn
                    </div>

                </div>
                """
            )


def render_profit_contribution(data):
    total = data["net_profit"].sum()

    if total <= 0 or (data["net_profit"] < 0).any():
        return

    colors = [
        "#176b60",
        "#c47a50",
        "#8c9e94",
    ]

    bars = []
    labels = []

    for i, row in enumerate(data.itertuples(index=False)):
        share = row.net_profit / total * 100
        color = colors[i % len(colors)]

        bars.append(
            f"""
            <div style="
                width: {share:.5f}%;
                background: {color};
                height: 100%;
            "></div>
            """
        )

        labels.append(
            f"""
            <div style="
                display: flex;
                align-items: center;
                gap: 7px;
                font-size: 13px;
                color: #43564d;
            ">
                <span style="
                    display: inline-block;
                    width: 10px;
                    height: 10px;
                    border-radius: 3px;
                    background: {color};
                "></span>

                {escape(row.segment)}
                <strong>{share:.1f}%</strong>
            </div>
            """
        )

    st.html(
        f"""
        <div style="margin: 18px 0 12px;">

            <div class="sv-chart-title">
                Contribution to campaign profit
            </div>

            <div style="
                display: flex;
                height: 16px;
                overflow: hidden;
                border-radius: 6px;
                margin: 14px 0 12px;
            ">
                {''.join(bars)}
            </div>

            <div style="
                display: flex;
                gap: 24px;
                flex-wrap: wrap;
            ">
                {''.join(labels)}
            </div>

        </div>
        """
    )


def render_segment_insight(dimension, data):
    indexed = data.set_index("segment")

    if dimension == "Customer type":
        retail = indexed.loc["Retail"]
        wholesale = indexed.loc["Wholesale"]

        insight = (
            f"Retail customers contributed "
            f"<strong>{retail['profit_contribution_pct']:.1f}%</strong> "
            f"of simulated profit. The campaign contacted "
            f"{int(wholesale['contacts'])} of the "
            f"{int(wholesale['customers'])} wholesale-proxy customers."
        )

    elif dimension == "Purchase behaviour":
        single = indexed.loc["Single-order"]

        insight = (
            f"Single-order buyers contributed "
            f"<strong>{single['profit_contribution_pct']:.1f}%</strong> "
            f"of simulated profit despite a churn-ranking ROC-AUC of "
            f"{single['roc_auc']:.3f}. Their historical spending "
            f"remains important to the targeting decision."
        )

    else:
        international = indexed.loc["International"]

        population_share = (
            international["customers"] / data["customers"].sum() * 100
        )

        insight = (
            f"International customers represented "
            f"<strong>{population_share:.1f}%</strong> of eligible "
            f"customers and contributed "
            f"<strong>{international['profit_contribution_pct']:.1f}%</strong> "
            f"of simulated profit. The simulation assumes equal "
            f"margins and contact costs across countries."
        )

    st.html(f'<div class="sv-insight">{insight}</div>')


def render_model_table(data):
    st.markdown("**How reliable is the model for each group?**")

    display = data[[
        "segment",
        "customers",
        "churn_rate_pct",
        "predicted_risk_pct",
        "calibration_gap_pp",
        "roc_auc",
        "pr_auc",
        "brier_score",
    ]].copy()

    display.columns = [
        "Segment",
        "Customers",
        "Actual churn",
        "Predicted risk",
        "Gap (pp)",
        "ROC-AUC",
        "PR-AUC",
        "Brier",
    ]

    display["Actual churn"] = display["Actual churn"].map(percent)
    display["Predicted risk"] = display["Predicted risk"].map(percent)

    display["Gap (pp)"] = display["Gap (pp)"].map(
        lambda value: f"{value:+.2f}"
    )

    st.dataframe(
        display.round(4),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "A positive gap means average predicted risk exceeds "
        "observed churn. The gap is measured in percentage points."
    )

    small = data[data["small_sample"]]

    for row in small.itertuples(index=False):
        st.warning(
            f"{row.segment} contains {int(row.customers)} customers "
            f"and {int(row.churners)} churners. "
            "Performance estimates for this group may be unstable."
        )


def render_sensitivity(sensitivity, concentration):
    st.markdown("**What happens without wholesale customers?**")

    value = sensitivity[
        sensitivity["policy"] == "C"
    ].set_index("scenario")

    original = value.loc["All customers", "net_profit"]

    retail = value.loc[
        "Retail customers only",
        "net_profit",
    ]

    retained = (
        retail / original * 100
        if original > 0
        else None
    )

    left, middle, right = st.columns(3)

    with left:
        st.metric(
            "Original profit",
            money(original),
        )

    with middle:
        st.metric(
            "Retail-only profit",
            money(retail),
        )

    with right:
        st.metric(
            "Profit retained",
            f"{retained:.1f}%" if retained is not None else "—",
        )

    st.caption(
        "Wholesale-proxy customers are excluded and the original "
        "budget is reallocated across eligible retail customers."
    )

    st.markdown("**How concentrated is the profit?**")

    display = concentration[[
        "top_n",
        "share_of_positive_profit_pct",
        "profit_without_top_n",
    ]].copy()

    display.columns = [
        "Largest positive contributions removed",
        "Share of positive profit",
        "Remaining net profit",
    ]

    display["Share of positive profit"] = (
        display["Share of positive profit"].map(percent)
    )

    display["Remaining net profit"] = (
        display["Remaining net profit"].map(money)
    )

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
    )

    top_twenty = concentration[
        concentration["top_n"] == 20
    ].iloc[0]

    st.html(
        f"""
        <div class="sv-insight">
            The 20 largest positive contributions account for
            <strong>
                {top_twenty['share_of_positive_profit_pct']:.1f}%
            </strong>
            of all positive campaign profit. Removing these
            contributions leaves
            <strong>
                {money(top_twenty['profit_without_top_n'])}
            </strong>
            in simulated net profit.
        </div>
        """
    )

    st.caption(
        "This retrospective sensitivity check removes positive "
        "contributions without reallocating campaign slots."
    )


def render_slice_audit():
    required = [
        "slice_model_metrics.csv",
        "slice_policy_metrics.csv",
        "wholesale_sensitivity.csv",
        "profit_concentration.csv",
    ]

    if any(
        not (REPORT_DIR / filename).exists()
        for filename in required
    ):
        st.info("Customer segment analysis is currently unavailable.")
        return

    model = load_report("slice_model_metrics.csv")
    policies = load_report("slice_policy_metrics.csv")
    sensitivity = load_report("wholesale_sensitivity.csv")
    concentration = load_report("profit_concentration.csv")

    cutoff = model["cutoff"].max()

    model = model[model["cutoff"] == cutoff]

    policies = policies[
        (policies["cutoff"] == cutoff)
        & (policies["policy"] == "C")
    ]

    sensitivity = sensitivity[
        sensitivity["cutoff"] == cutoff
    ]

    concentration = concentration[
        concentration["cutoff"] == cutoff
    ]

    st.caption(
        "Final test window · Expected-value targeting · "
        "Default campaign assumptions · Fixed historical analysis"
    )

    dimension = st.radio(
        "Compare customers by",
        options=[
            "Customer type",
            "Purchase behaviour",
            "Geography",
        ],
        horizontal=True,
        key="slice_dimension",
    )

    segment_model = model[model["dimension"] == dimension]

    segment_policy = policies[
        policies["dimension"] == dimension
    ]

    data = segment_model.merge(
        segment_policy,
        on=["cutoff", "dimension", "segment", "customers"],
        how="inner",
        validate="one_to_one",
    )

    data = data.sort_values(
        "customers",
        ascending=False,
    )

    if data.empty:
        st.warning("No segment results available.")
        return

    render_segment_cards(data)

    render_profit_contribution(data)

    render_segment_insight(dimension, data)

    render_model_table(data)

    if dimension == "Customer type":
        st.divider()
        render_sensitivity(sensitivity, concentration)

    st.caption(
        "Customers are ranked across the complete population before "
        "their outcomes are grouped by segment. Each comparison "
        "represents the same campaign budget."
    )