from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports"


@st.cache_data(show_spinner=False)
def read_drift_report(path, modified_time):
    return pd.read_csv(path)


def load_report(filename):
    path = REPORT_DIR / filename

    return read_drift_report(
        path,
        path.stat().st_mtime_ns,
    )


def heatmap_color(value, metric):
    if pd.isna(value):
        return "#efeee7", "#586861"

    if metric == "psi":
        if value > 0.25:
            return "#a94b29", "#ffffff"

        if value >= 0.10:
            return "#efc7a4", "#65371e"

        if value >= 0.05:
            return "#badbc9", "#194b40"

        return "#e2efe6", "#235747"

    # KS uses a continuous visual scale without severity labels.
    strength = min(max(value / 0.30, 0), 1)

    light = (232, 242, 234)
    dark = (23, 107, 96)

    rgb = tuple(
        round(start + strength * (end - start))
        for start, end in zip(light, dark)
    )

    background = f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"
    foreground = "#ffffff" if strength > 0.64 else "#173e35"

    return background, foreground


def render_heatmap(windows):
    metric_choice = st.radio(
        "Drift measure",
        options=[
            "Population Stability Index (PSI)",
            "Kolmogorov–Smirnov (KS)",
        ],
        horizontal=True,
        key="drift_measure",
    )

    metric = (
        "psi"
        if metric_choice.startswith("Population")
        else "ks_statistic"
    )

    table = windows.pivot(
        index="feature_name",
        columns="comparison_cutoff",
        values=metric,
    )

    feature_order = [
        "Recency",
        "90-day frequency",
        "180-day frequency",
        "90-day spend",
        "Average order value",
        "Product diversity",
    ]

    table = table.reindex(feature_order)

    headers = "".join(
        f"""
        <th style="
            padding: 12px 8px;
            font-size: 12px;
            font-weight: 600;
            color: #586861;
            text-align: center;
        ">
            {pd.Timestamp(date).strftime("%b %Y")}
        </th>
        """
        for date in table.columns
    )

    rows = []

    for feature, values in table.iterrows():
        cells = []

        for value in values:
            background, foreground = heatmap_color(
                value,
                metric,
            )

            label = "—" if pd.isna(value) else f"{value:.4f}"

            cells.append(
                f"""
                <td style="
                    background: {background};
                    color: {foreground};
                    padding: 14px 10px;
                    border-radius: 7px;
                    font-size: 14px;
                    font-weight: 600;
                    text-align: center;
                    font-variant-numeric: tabular-nums;
                ">
                    {label}
                </td>
                """
            )

        rows.append(
            f"""
            <tr>
                <td style="
                    padding: 12px 10px 12px 0;
                    color: #344b42;
                    font-size: 13px;
                    font-weight: 500;
                    white-space: nowrap;
                ">
                    {escape(feature)}
                </td>

                {''.join(cells)}
            </tr>
            """
        )

    st.html(
        f"""
        <div style="overflow-x: auto; margin: 10px 0;">

            <table style="
                width: 100%;
                min-width: 510px;
                border-collapse: separate;
                border-spacing: 5px;
            ">

                <thead>
                    <tr>
                        <th style="
                            text-align: left;
                            font-size: 12px;
                            color: #586861;
                        ">
                            Customer feature
                        </th>

                        {headers}
                    </tr>
                </thead>

                <tbody>
                    {''.join(rows)}
                </tbody>

            </table>

        </div>
        """
    )

    if metric == "psi":
        st.html(
            """
            <div style="
                display: flex;
                flex-wrap: wrap;
                gap: 20px;
                font-size: 12px;
                color: #586861;
                margin: 8px 0 14px;
            ">
                <span>
                    <span style="color: #488965;">●</span>
                    Stable &lt; 0.10
                </span>

                <span>
                    <span style="color: #bd793c;">●</span>
                    Moderate 0.10–0.25
                </span>

                <span>
                    <span style="color: #a94b29;">●</span>
                    Large &gt; 0.25
                </span>
            </div>
            """
        )

        st.caption(
            "PSI compares the proportions of customers in fixed "
            "feature bins. Thresholds are monitoring guidelines."
        )

    else:
        st.caption(
            "Darker cells indicate larger differences between "
            "empirical distributions. A KS statistic of 0.20 means "
            "a maximum cumulative difference of 20 percentage points. "
            "The colour scale saturates at 0.30."
        )


def render_churn_chart(target):
    evaluated = target.dropna(
        subset=["predicted_churn_pct"]
    ).copy()

    evaluated["cutoff"] = pd.to_datetime(
        evaluated["cutoff"]
    )

    evaluated = evaluated.sort_values("cutoff")

    evaluated["window"] = evaluated["cutoff"].dt.strftime(
        "%b %Y"
    )

    order = evaluated["window"].tolist()

    plot_data = evaluated[[
        "window",
        "churn_rate_pct",
        "predicted_churn_pct",
    ]].rename(columns={
        "churn_rate_pct": "Observed churn",
        "predicted_churn_pct": "Predicted churn",
    })

    plot_data = plot_data.melt(
        id_vars="window",
        var_name="Measure",
        value_name="Churn",
    )

    chart = (
        alt.Chart(plot_data)
        .mark_line(
            point=alt.OverlayMarkDef(
                filled=True,
                size=80,
            ),
            strokeWidth=3,
        )
        .encode(
            x=alt.X(
                "window:N",
                sort=order,
                title=None,
                axis=alt.Axis(
                    labelAngle=0,
                    labelColor="#586861",
                    labelPadding=10,
                ),
            ),
            y=alt.Y(
                "Churn:Q",
                title="Churn rate (%)",
                scale=alt.Scale(
                    domain=[0, max(70, plot_data["Churn"].max() + 5)]
                ),
                axis=alt.Axis(
                    grid=True,
                    gridColor="#e7e7df",
                    labelColor="#586861",
                ),
            ),
            color=alt.Color(
                "Measure:N",
                scale=alt.Scale(
                    domain=[
                        "Observed churn",
                        "Predicted churn",
                    ],
                    range=[
                        "#176b60",
                        "#c66c40",
                    ],
                ),
                legend=alt.Legend(
                    title=None,
                    orient="top",
                ),
            ),
            strokeDash=alt.StrokeDash(
                "Measure:N",
                scale=alt.Scale(
                    domain=[
                        "Observed churn",
                        "Predicted churn",
                    ],
                    range=[
                        [1, 0],
                        [6, 4],
                    ],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("window:N", title="Cutoff"),
                alt.Tooltip("Measure:N"),
                alt.Tooltip(
                    "Churn:Q",
                    format=".2f",
                    title="Churn (%)",
                ),
            ],
        )
        .properties(height=280)
        .configure_view(strokeWidth=0)
    )

    st.altair_chart(
        chart,
        width="stretch",
        theme=None,
    )

    final = evaluated.iloc[-1]

    st.html(
        f"""
        <div class="sv-insight">
            In the final test window, average predicted risk was
            <strong>{final['predicted_churn_pct']:.2f}%</strong>
            while observed churn was
            <strong>{final['churn_rate_pct']:.2f}%</strong>.
            The model overestimated churn by
            <strong>{final['prediction_gap_pp']:.2f}
            percentage points</strong>.
        </div>
        """
    )


def render_seasonality(monthly, seasons):
    summary = (
        monthly.groupby("season")
        .agg(
            months=("month", "size"),
            daily_revenue=("revenue_per_day", "mean"),
            daily_invoices=("invoices_per_day", "mean"),
            customers=("purchasing_customers", "mean"),
        )
    )

    q4 = summary.loc["Q4"]
    other = summary.loc["Non-Q4"]

    change = (
        q4["daily_revenue"] / other["daily_revenue"] - 1
    ) * 100

    st.markdown("**How different was the holiday quarter?**")

    left, middle, right = st.columns(3)

    with left:
        st.metric(
            "Non-Q4 daily revenue",
            f"£{other['daily_revenue']:,.0f}",
        )

    with middle:
        st.metric(
            "Q4 daily revenue",
            f"£{q4['daily_revenue']:,.0f}",
        )

    with right:
        st.metric(
            "Seasonal difference",
            f"{change:+.2f}%",
        )

    st.caption(
        f"Based on {int(q4['months'])} Q4 months and "
        f"{int(other['months'])} non-Q4 months. "
        "The incomplete December 2011 period is excluded."
    )

    seasonal_recency = seasons[
        seasons["feature"] == "recency_days"
    ].copy()

    seasonal_recency = seasonal_recency[[
        "comparison",
        "reference_mean",
        "comparison_mean",
        "psi",
        "ks_statistic",
    ]]

    seasonal_recency.columns = [
        "Comparison",
        "Other mean recency",
        "Q4 mean recency",
        "PSI",
        "KS",
    ]

    st.dataframe(
        seasonal_recency.round(4),
        hide_index=True,
        width="stretch",
    )

    st.caption(
        "Q4 purchase history refers to the January snapshot's "
        "preceding 90 days. Q4 prediction cutoff refers to "
        "the October snapshot. Each seasonal comparison contains "
        "only one Q4 snapshot."
    )


def render_drift_analysis():
    required = [
        "drift_windows.csv",
        "drift_seasons.csv",
        "monthly_seasonality.csv",
        "target_drift.csv",
    ]

    if any(
        not (REPORT_DIR / filename).exists()
        for filename in required
    ):
        st.info("Drift analysis is currently unavailable.")
        return

    windows = load_report("drift_windows.csv")
    seasons = load_report("drift_seasons.csv")
    monthly = load_report("monthly_seasonality.csv")
    target = load_report("target_drift.csv")

    stable = int((windows["drift_level"] == "Stable").sum())

    largest = windows.loc[windows["psi"].idxmax()]

    st.caption(
        "Reference population · 1 July 2010 · "
        "2,018 active customers · Six monitored features"
    )

    st.markdown("**How much have customer characteristics changed?**")

    render_heatmap(windows)

    st.html(
        f"""
        <div class="sv-insight">
            <strong>{stable} of {len(windows)} comparisons</strong>
            remained below the PSI monitoring threshold of 0.10.
            The largest shift occurred in
            <strong>{escape(largest['feature_name'].lower())}</strong>
            during {pd.Timestamp(largest['comparison_cutoff']).strftime("%B %Y")},
            with PSI {largest['psi']:.4f} and
            KS {largest['ks_statistic']:.4f}.
        </div>
        """
    )

    st.markdown("**Why did January recency change so sharply?**")

    st.write(
        "The last recorded purchase before January occurred "
        "on 23 December 2010. The eight subsequent calendar days "
        "contain no retained purchase records."
    )

    st.write(
        "This left the 0–3 day recency group empty in January, "
        "compared with 231 customers in the July reference population. "
        "Empty bins amplify PSI, so the result should be interpreted "
        "alongside the KS statistic."
    )

    st.caption(
        "The transaction history alone cannot distinguish a holiday "
        "closure from a gap in data coverage."
    )

    st.divider()

    st.markdown("**Did churn change even when features were stable?**")

    render_churn_chart(target)

    st.caption(
        "All six monitored features remained below PSI 0.10 in "
        "September 2011. Monitoring realised churn and calibration "
        "is therefore important alongside input distributions."
    )

    st.divider()

    render_seasonality(monthly, seasons)