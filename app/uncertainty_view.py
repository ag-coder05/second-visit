from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"

STRATEGIES = {
    "A": "Recency",
    "B": "Churn risk",
    "C": "Expected value",
}

COLORS = {
    "A": "#c58a58",
    "B": "#b8542d",
    "C": "#176b60",
}


@st.cache_data(show_spinner=False)
def read_uncertainty_report(path, modified_time):
    return pd.read_csv(path)


def load_report(filename):
    path = REPORT_DIR / filename

    return read_uncertainty_report(
        path,
        path.stat().st_mtime_ns,
    )


def money(value):
    if pd.isna(value):
        return "—"

    if value < 0:
        return f"−${abs(value):,.2f}"

    return f"${value:,.2f}"


def render_confidence_intervals(summary):
    st.markdown("**How much could campaign profit vary?**")

    order = list(STRATEGIES.values())

    base = alt.Chart(summary).encode(
        y=alt.Y(
            "strategy:N",
            title=None,
            sort=order,
            axis=alt.Axis(
                labelColor="#344b42",
                labelFontSize=13,
                labelPadding=12,
            ),
        ),
        color=alt.Color(
            "strategy:N",
            scale=alt.Scale(
                domain=order,
                range=list(COLORS.values()),
            ),
            legend=None,
        ),
        tooltip=[
            alt.Tooltip("strategy:N", title="Strategy"),
            alt.Tooltip(
                "original_profit:Q",
                title="Original profit",
                format="$,.2f",
            ),
            alt.Tooltip(
                "ci_lower:Q",
                title="Lower 95% bound",
                format="$,.2f",
            ),
            alt.Tooltip(
                "ci_upper:Q",
                title="Upper 95% bound",
                format="$,.2f",
            ),
        ],
    )

    intervals = base.mark_rule(
        strokeWidth=6,
        opacity=0.65,
    ).encode(
        x=alt.X(
            "ci_lower:Q",
            title="Simulated net profit ($)",
            axis=alt.Axis(
                format="$,.0f",
                gridColor="#e7e7df",
                labelColor="#586861",
            ),
        ),
        x2="ci_upper:Q",
    )

    points = base.mark_point(
        filled=True,
        size=150,
        stroke="white",
        strokeWidth=1.5,
    ).encode(
        x="original_profit:Q",
    )

    zero = alt.Chart(
        pd.DataFrame({"zero": [0]})
    ).mark_rule(
        color="#7a8781",
        strokeDash=[5, 4],
    ).encode(
        x="zero:Q",
    )

    chart = (
        (zero + intervals + points)
        .properties(height=190)
        .configure_view(strokeWidth=0)
    )

    st.altair_chart(
        chart,
        width="stretch",
        theme=None,
    )

    st.caption(
        "Each line represents the 95% percentile bootstrap interval. "
        "The dot marks the original simulated profit. "
        "The dashed line represents break-even."
    )

    display = summary[[
        "strategy",
        "original_profit",
        "ci_lower",
        "ci_upper",
        "positive_share_pct",
    ]].copy()

    display.columns = [
        "Strategy",
        "Original profit",
        "Lower 95%",
        "Upper 95%",
        "Profitable resamples",
    ]

    for column in [
        "Original profit",
        "Lower 95%",
        "Upper 95%",
    ]:
        display[column] = display[column].map(money)

    display["Profitable resamples"] = (
        display["Profitable resamples"].map(
            lambda value: f"{value:.1f}%"
        )
    )

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
    )

    value = summary[summary["policy"] == "C"].iloc[0]

    if value["ci_lower"] > 0:
        interpretation = (
            "The entire interval lies above zero under the "
            "default campaign assumptions."
        )
    elif value["ci_upper"] < 0:
        interpretation = (
            "The entire interval lies below zero under the "
            "default campaign assumptions."
        )
    else:
        interpretation = (
            "The interval includes zero, so customer sampling "
            "uncertainty includes the possibility of a loss."
        )

    st.html(
        f"""
        <div class="sv-insight">
            Expected-value targeting generated positive simulated
            profit in <strong>{value['positive_share_pct']:.1f}%</strong>
            of bootstrap resamples. Its 95% interval ranges from
            <strong>{money(value['ci_lower'])}</strong> to
            <strong>{money(value['ci_upper'])}</strong>.
            {interpretation}
        </div>
        """
    )


def choose_policy(label, key):
    return st.radio(
        label,
        options=["C", "A", "B"],
        format_func=lambda policy: STRATEGIES[policy],
        horizontal=True,
        key=key,
    )


def render_distribution(draws, summary):
    st.markdown("**Explore the simulated profit distribution**")

    policy = choose_policy(
        "Strategy to inspect",
        "bootstrap_strategy",
    )

    values = draws[[policy]].rename(
        columns={policy: "profit"}
    )

    selected = summary[summary["policy"] == policy].iloc[0]

    histogram = (
        alt.Chart(values)
        .mark_bar(
            color=COLORS[policy],
            opacity=0.8,
            cornerRadiusTopLeft=2,
            cornerRadiusTopRight=2,
        )
        .encode(
            x=alt.X(
                "profit:Q",
                bin=alt.Bin(maxbins=36),
                title="Simulated net profit ($)",
                axis=alt.Axis(format="$,.0f"),
            ),
            y=alt.Y(
                "count():Q",
                title="Bootstrap samples",
                axis=alt.Axis(gridColor="#e7e7df"),
            ),
            tooltip=[
                alt.Tooltip(
                    "profit:Q",
                    bin=alt.Bin(maxbins=36),
                    title="Profit range",
                    format="$,.0f",
                ),
                alt.Tooltip(
                    "count():Q",
                    title="Samples",
                ),
            ],
        )
    )

    bounds = pd.DataFrame({
        "bound": [
            selected["ci_lower"],
            selected["ci_upper"],
        ]
    })

    interval_lines = (
        alt.Chart(bounds)
        .mark_rule(
            color="#253e37",
            strokeDash=[5, 4],
            strokeWidth=1.5,
        )
        .encode(x="bound:Q")
    )

    chart = (
        (histogram + interval_lines)
        .properties(height=235)
        .configure_view(strokeWidth=0)
    )

    st.altair_chart(
        chart,
        width="stretch",
        theme=None,
    )

    st.caption(
        "The dashed lines mark the 2.5th and 97.5th percentiles "
        "of the resampled campaign profits."
    )


def render_paired_comparisons(differences):
    st.markdown("**How consistently does one strategy outperform another?**")

    display = differences[[
        "comparison",
        "original_difference",
        "ci_lower",
        "ci_upper",
        "positive_share_pct",
    ]].copy()

    display.columns = [
        "Comparison",
        "Profit difference",
        "Lower 95%",
        "Upper 95%",
        "First strategy wins",
    ]

    for column in [
        "Profit difference",
        "Lower 95%",
        "Upper 95%",
    ]:
        display[column] = display[column].map(money)

    display["First strategy wins"] = (
        display["First strategy wins"].map(
            lambda value: f"{value:.1f}%"
        )
    )

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Both strategies are evaluated on the same customer "
        "resample. A positive difference favours the first strategy."
    )


def render_heatmap(heatmap, thresholds, fixed):
    st.markdown("**When does the campaign become profitable?**")

    st.write(
        "Explore how save rate and gross margin affect simulated "
        "profit while holding the budget and contact cost fixed."
    )

    policy = choose_policy(
        "Campaign strategy",
        "heatmap_strategy",
    )

    data = heatmap[
        heatmap["policy"] == policy
    ].copy()

    margins = sorted(data["margin_pct"].unique().tolist())

    save_rates = sorted(
        data["save_rate_pct"].unique().tolist(),
        reverse=True,
    )

    max_gain = max(float(data["net_profit"].max()), 1.0)
    max_loss = max(abs(float(data["net_profit"].min())), 1.0)

    base = alt.Chart(data).encode(
        x=alt.X(
            "margin_pct:O",
            sort=margins,
            title="Gross margin (%)",
            axis=alt.Axis(
                labelAngle=0,
                labelPadding=8,
            ),
        ),
        y=alt.Y(
            "save_rate_pct:O",
            sort=save_rates,
            title="Save rate (%)",
            axis=alt.Axis(
                labelPadding=8,
            ),
        ),
    )

    cells = base.mark_rect(
        cornerRadius=3,
        stroke="#faf8f3",
        strokeWidth=1.5,
    ).encode(
        color=alt.Color(
            "net_profit:Q",
            title="Net profit ($)",
            scale=alt.Scale(
                domain=[-max_loss, 0, max_gain],
                range=["#c9623f", "#f1eee6", "#176b60"],
                clamp=True,
            ),
            legend=alt.Legend(
                orient="bottom",
                gradientLength=220,
                format="$,.0f",
            ),
        ),
        tooltip=[
            alt.Tooltip(
                "margin_pct:O",
                title="Gross margin (%)",
            ),
            alt.Tooltip(
                "save_rate_pct:O",
                title="Save rate (%)",
            ),
            alt.Tooltip(
                "contacts:Q",
                title="Customers contacted",
                format=",",
            ),
            alt.Tooltip(
                "campaign_cost:Q",
                title="Campaign cost",
                format="$,.2f",
            ),
            alt.Tooltip(
                "net_profit:Q",
                title="Simulated profit",
                format="$,.2f",
            ),
            alt.Tooltip(
                "outcome:N",
                title="Outcome",
            ),
        ],
    )

    default_point = base.transform_filter(
        (alt.datum.margin_pct == 30)
        & (alt.datum.save_rate_pct == 25)
    ).mark_rect(
        fillOpacity=0,
        stroke="#172d27",
        strokeWidth=3,
        cornerRadius=3,
    )

    default_marker = base.transform_filter(
        (alt.datum.margin_pct == 30)
        & (alt.datum.save_rate_pct == 25)
    ).mark_text(
        text="★",
        color="#172d27",
        fontSize=17,
        fontWeight="bold",
    )

    boundary_data = thresholds[
        (thresholds["policy"] == policy)
        & thresholds["first_profitable_save_rate_pct"].notna()
    ].copy()

    boundary_data["first_profitable_save_rate_pct"] = (
        boundary_data["first_profitable_save_rate_pct"].astype(int)
    )

    boundary = (
        alt.Chart(boundary_data)
        .mark_point(
            shape="diamond",
            filled=True,
            size=42,
            color="#ffffff",
            stroke="#263e36",
            strokeWidth=1,
        )
        .encode(
            x=alt.X(
                "margin_pct:O",
                sort=margins,
            ),
            y=alt.Y(
                "first_profitable_save_rate_pct:O",
                sort=save_rates,
            ),
            tooltip=[
                alt.Tooltip(
                    "margin_pct:O",
                    title="Gross margin (%)",
                ),
                alt.Tooltip(
                    "first_profitable_save_rate_pct:O",
                    title="First profitable tested save rate (%)",
                ),
            ],
        )
    )

    chart = (
        (cells + boundary + default_point + default_marker)
        .properties(height=390)
        .configure_view(strokeWidth=0)
    )

    st.altair_chart(
        chart,
        width="stretch",
        theme=None,
    )

    st.caption(
        "Orange indicates a loss, teal indicates a profit and "
        "neutral cells represent approximately zero profit. "
        "The star marks the default campaign. Diamonds mark the "
        "first profitable tested save rate at each margin."
    )

    st.caption(
        "Each cell recalculates customer selection. "
        "The grid uses five-percentage-point increments. "
        "Expected-value targeting may leave the budget unused."
    )

    selected_threshold = fixed[
        fixed["policy"] == policy
    ].iloc[0]

    rate = selected_threshold["break_even_save_rate_pct"]
    margin = selected_threshold["break_even_margin_pct"]

    st.markdown("**Break-even for the original selected customers**")

    left, right = st.columns(2)

    with left:
        st.metric(
            "Required save rate at 30% margin",
            f"{rate:.2f}%" if np.isfinite(rate) else "—",
        )

    with right:
        st.metric(
            "Required margin at 25% save rate",
            f"{margin:.2f}%" if np.isfinite(margin) else "—",
        )

    st.caption(
        "These analytical thresholds hold the original customer "
        "selection fixed. The heatmap above allows selection "
        "to change with each scenario."
    )


def render_uncertainty_analysis():
    required = [
        "bootstrap_draws.csv",
        "bootstrap_summary.csv",
        "bootstrap_differences.csv",
        "profit_heatmap.csv",
        "grid_break_even.csv",
        "fixed_break_even.csv",
    ]

    if any(
        not (REPORT_DIR / filename).exists()
        for filename in required
    ):
        st.info(
            "Profit uncertainty reports are currently unavailable."
        )
        return

    summary = load_report("bootstrap_summary.csv")
    draws = load_report("bootstrap_draws.csv")
    differences = load_report("bootstrap_differences.csv")
    heatmap = load_report("profit_heatmap.csv")
    thresholds = load_report("grid_break_even.csv")
    fixed = load_report("fixed_break_even.csv")

    st.caption(
        f"Final test population · {len(draws):,} paired bootstrap "
        "samples · $2,850 budget · $15 contact cost"
    )

    st.caption(
        "Bootstrap intervals use the default 25% save rate and "
        "30% margin. These historical results remain fixed when "
        "the campaign planner sliders change."
    )

    render_confidence_intervals(summary)

    st.divider()

    render_distribution(draws, summary)

    render_paired_comparisons(differences)

    st.divider()

    render_heatmap(heatmap, thresholds, fixed)

    st.info(
        "These intervals quantify customer sampling uncertainty "
        "conditional on the fitted model and campaign assumptions. "
        "They do not establish the causal effectiveness of retention "
        "offers or capture future changes in purchasing behaviour."
    )