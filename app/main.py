import sys
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

# Streamlit runs the entry point from the app directory.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.policies import (
    DEFAULT_BUDGET,
    DEFAULT_COST,
    DEFAULT_MARGIN,
    DEFAULT_SAVE_RATE,
    build_customer_decisions,
    compare_policies,
)
from app.slice_view import render_slice_audit
from app.drift_view import render_drift_analysis
from app.uncertainty_view import render_uncertainty_analysis
RESULTS_DIR = ROOT / "results"
REPORT_DIR = ROOT / "reports"
STYLE_PATH = ROOT / "app" / "style.css"

REPOSITORY = "https://github.com/ag-coder05/second-visit"


st.set_page_config(
    page_title="Second Visit · Retention Planner",
    page_icon="↗",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def html(content):
    st.html(content)


def money(value, signed=False):
    if pd.isna(value):
        return "—"

    if abs(value) < 0.005:
        return "$0.00"

    if value < 0:
        return f"−${abs(value):,.2f}"

    prefix = "+" if signed else ""

    return f"{prefix}${value:,.2f}"


def percentage(value):
    if pd.isna(value):
        return "—"

    return f"{value:,.2f}%"


def section(number, title, description):
    html(
        f"""
        <div class="sv-section">
            <div class="sv-number">{number}</div>
            <div class="sv-heading">{title}</div>
        </div>
        <div class="sv-description">{description}</div>
        """
    )


@st.cache_data(show_spinner=False)
def load_customers(path, modified_time):
    return pd.read_csv(
        path,
        dtype={"customer_id": "string"},
        parse_dates=["cutoff", "horizon_end"],
    )


@st.cache_data(show_spinner=False)
def load_report(path, modified_time):
    return pd.read_csv(path)


def read_report(filename):
    path = REPORT_DIR / filename
    return load_report(path, path.stat().st_mtime_ns)


def reset_campaign():
    st.session_state["budget"] = DEFAULT_BUDGET
    st.session_state["cost"] = DEFAULT_COST
    st.session_state["margin"] = int(DEFAULT_MARGIN * 100)
    st.session_state["save_rate"] = int(DEFAULT_SAVE_RATE * 100)


def next_disagreement(customer_ids):
    if not customer_ids:
        return

    current = st.session_state.get("selected_customer")

    if current in customer_ids:
        position = customer_ids.index(current)
        next_position = (position + 1) % len(customer_ids)
    else:
        next_position = 0

    st.session_state["selected_customer"] = customer_ids[next_position]


def render_header(customers):
    cutoff = customers["cutoff"].iloc[0]
    end = customers["horizon_end"].iloc[0] - pd.Timedelta(days=1)

    html(
        f"""
        <div class="sv-brand">
            <div class="sv-logo">
                <span class="sv-mark">↗</span>
                Second Visit.
            </div>
            <div class="sv-brand-note">
                Retail retention planner
            </div>
        </div>

        <div class="sv-eyebrow">The retention decision</div>

        <div class="sv-title">
            Who is worth<br>
            <em>bringing back?</em>
        </div>

        <div class="sv-intro">
            A limited budget. Thousands of customers.
            Explore how choosing who to contact changes the
            financial outcome of a retention campaign.
        </div>

        <div class="sv-meta">
            <span><strong>{len(customers):,}</strong> eligible customers</span>
            <span><strong>90 days</strong> prediction horizon</span>
            <span>
                {cutoff.strftime("%d %b %Y")} – {end.strftime("%d %b %Y")}
            </span>
        </div>
        """
    )


def campaign_controls():
    section(
        "01",
        "Set your campaign",
        "Adjust the assumptions below to compare three ways "
        "of spending the same budget.",
    )

    if "budget" not in st.session_state:
        reset_campaign()

    c1, c2, c3, c4 = st.columns(4, gap="medium")

    with c1:
        budget = st.slider(
            "Campaign budget",
            min_value=0,
            max_value=20000,
            step=50,
            format="$%d",
            key="budget",
            help="Maximum amount available for customer outreach.",
        )

    with c2:
        cost = st.slider(
            "Cost per customer",
            min_value=1,
            max_value=100,
            step=1,
            format="$%d",
            key="cost",
            help="Cost of contacting one customer.",
        )

    with c3:
        margin = st.slider(
            "Gross margin",
            min_value=0,
            max_value=100,
            step=1,
            format="%d%%",
            key="margin",
            help="Share of retained revenue that becomes gross profit.",
        )

    with c4:
        save_rate = st.slider(
            "Save rate",
            min_value=0,
            max_value=100,
            step=1,
            format="%d%%",
            key="save_rate",
            help="Assumed fraction of contacted churners who are retained.",
        )

    left, right = st.columns([4, 1])

    with left:
        st.caption(
            "Scenario dollars · Historical spending uses a 1:1 "
            "GBP-to-scenario-dollar assumption."
        )

    with right:
        st.button(
            "Reset defaults",
            on_click=reset_campaign,
            width="stretch",
        )

    return {
        "budget": budget,
        "cost": cost,
        "margin": margin / 100,
        "save_rate": save_rate / 100,
    }


def render_result(summary, settings, total_customers):
    best = summary.loc[summary["net_profit"].idxmax()]

    budget = settings["budget"]

    if best["net_profit"] > 0:
        strategy = best["strategy"]
        profit = best["net_profit"]
        roi = best["roi_pct"]
        contacts = int(best["contacts"])
        spent = best["campaign_cost"]
        unspent = best["unspent_budget"]

        descriptions = {
            "A": (
                "Contact customers who have gone the longest "
                "without making another purchase."
            ),
            "B": (
                "Prioritise customers with the highest predicted "
                "probability of leaving."
            ),
            "C": (
                "Prioritise customers whose potential retained margin "
                "outweighs the cost of contacting them."
            ),
        }

        description = descriptions[best["policy"]]

    else:
        strategy = "Keep the budget"
        profit = 0
        roi = np.nan
        contacts = 0
        spent = 0
        unspent = budget

        if budget < settings["cost"]:
            description = (
                "The current budget cannot cover one customer contact."
            )
        else:
            description = (
                "None of the three strategies produced positive "
                "simulated profit under these assumptions."
            )

    used_pct = spent / budget * 100 if budget > 0 else 0

    html(
        f"""
        <div class="sv-hero">

            <div class="sv-eyebrow">
                Best historical outcome
            </div>

            <div class="sv-strategy">{strategy}</div>

            <div class="sv-hero-copy">{description}</div>

            <div class="sv-metrics">

                <div>
                    <div class="sv-metric-value">
                        {money(profit, signed=True)}
                    </div>
                    <div class="sv-metric-label">
                        Simulated net profit
                    </div>
                </div>

                <div>
                    <div class="sv-metric-value">
                        {percentage(roi)}
                    </div>
                    <div class="sv-metric-label">
                        Return on investment
                    </div>
                </div>

                <div>
                    <div class="sv-metric-value">
                        {contacts:,} / {total_customers:,}
                    </div>
                    <div class="sv-metric-label">
                        Customers contacted
                    </div>
                </div>

            </div>

            <div class="sv-budget-track">
                <div class="sv-budget-fill"
                     style="width: {used_pct:.4f}%;">
                </div>
            </div>

            <div class="sv-budget-text">
                <span>{money(spent)} allocated</span>
                <span>{money(unspent)} remaining</span>
            </div>

        </div>
        """
    )


def render_comparison(summary):
    max_profit = max(summary["net_profit"].abs().max(), 1)

    rows = []

    for row in summary.itertuples(index=False):
        profit = row.net_profit

        width = abs(profit) / max_profit * 48

        if profit >= 0:
            direction = "left: 50%;"
            color = "#227968"
            text_class = "sv-positive"
        else:
            direction = "right: 50%;"
            color = "#ce754b"
            text_class = "sv-negative"

        rows.append(
            f"""
            <div class="sv-chart-row">

                <div>
                    <div class="sv-policy-name">
                        {row.policy} · {row.strategy}
                    </div>
                    <div class="sv-policy-detail">
                        {int(row.contacts):,} contacts
                    </div>
                </div>

                <div class="sv-bar-area">
                    <div class="sv-zero"></div>
                    <div class="sv-bar"
                         style="{direction}
                                width: {width:.4f}%;
                                background: {color};">
                    </div>
                </div>

                <div class="sv-profit {text_class}">
                    {money(profit, signed=True)}
                </div>

                <div class="sv-roi">
                    {percentage(row.roi_pct)} ROI
                </div>

            </div>
            """
        )

    html(
        f"""
        <div class="sv-chart">

            <div class="sv-chart-title">
                How the strategies compare
            </div>

            <div class="sv-chart-subtitle">
                Simulated net profit after campaign costs.
                Losses extend left of zero and gains extend right.
            </div>

            {''.join(rows)}

        </div>
        """
    )

    indexed = summary.set_index("policy")

    risk = indexed.loc["B"]
    value = indexed.loc["C"]

    difference = value["net_profit"] - risk["net_profit"]

    if difference > 0:
        insight = (
            f"Expected-value targeting generated "
            f"<strong>{money(difference)} more simulated profit</strong> "
            f"than churn-risk targeting. "
            f"It reached {int(value['actual_churners_targeted'])} "
            f"customers who subsequently churned, compared with "
            f"{int(risk['actual_churners_targeted'])} for churn risk."
        )

    elif difference < 0:
        insight = (
            f"Churn-risk targeting generated "
            f"<strong>{money(abs(difference))} more simulated profit</strong> "
            f"than expected-value targeting under these settings."
        )

    else:
        insight = (
            "Expected-value and churn-risk targeting produced "
            "the same simulated net profit under these settings."
        )

    html(f'<div class="sv-insight">{insight}</div>')

    with st.expander("View the detailed campaign breakdown"):
        display = summary[[
            "strategy",
            "contacts",
            "actual_churners_targeted",
            "campaign_cost",
            "recovered_margin",
            "expected_profit",
            "net_profit",
            "roi_pct",
        ]].copy()

        display.columns = [
            "Strategy",
            "Contacts",
            "Churners reached",
            "Cost",
            "Recovered margin",
            "Forecast profit",
            "Simulated profit",
            "ROI",
        ]

        for column in [
            "Cost",
            "Recovered margin",
            "Forecast profit",
            "Simulated profit",
        ]:
            display[column] = display[column].map(money)

        display["ROI"] = display["ROI"].map(percentage)

        st.dataframe(
            display,
            hide_index=True,
            width="stretch",
        )

        st.caption(
            "Forecast profit uses predicted churn probabilities. "
            "Simulated profit uses observed churn outcomes and "
            "the assumed save rate."
        )


def customer_explanation(customer, settings):
    expected_value = customer["expected_value"]

    if settings["save_rate"] == 0:
        return (
            "With a zero save rate, the campaign cannot recover "
            "any customer spending."
        )

    if settings["margin"] == 0:
        return (
            "With a zero gross margin, retained purchases cannot "
            "cover the contact cost."
        )

    if customer["policy_C"] == "Target":
        return (
            f"This customer's expected contribution after contact "
            f"costs is <strong>{money(expected_value)}</strong>. "
            f"They rank within the available budget under the "
            f"expected-value strategy."
        )

    if expected_value <= 0:
        return (
            f"The expected recovered margin does not exceed the "
            f"{money(settings['cost'])} contact cost. "
            f"Skipping this customer avoids a non-positive "
            f"expected return."
        )

    return (
        f"This customer has a positive expected value of "
        f"<strong>{money(expected_value)}</strong>, but the current "
        f"budget has been allocated to higher-ranked customers."
    )


def render_customer_explorer(customer_table, settings):
    section(
        "03",
        "Look closer at a customer",
        "Search any customer in the final test window, or discover "
        "a case where the three targeting strategies disagree.",
    )

    customer_table = customer_table.copy()

    customer_table["customer_id"] = (
        customer_table["customer_id"].astype(str)
    )

    ids = sorted(customer_table["customer_id"].tolist())

    disagreements = (
        customer_table[customer_table["disagreement"]]
        .sort_values("expected_value", ascending=False)
    )

    disagreement_ids = disagreements["customer_id"].tolist()

    if (
        "selected_customer" not in st.session_state
        or st.session_state["selected_customer"] not in ids
    ):
        st.session_state["selected_customer"] = (
            "12415" if "12415" in ids else ids[0]
        )

    search, discover = st.columns([2, 1], vertical_alignment="bottom")

    with search:
        customer_id = st.selectbox(
            "Search by customer ID",
            options=ids,
            key="selected_customer",
        )

    with discover:
        st.button(
            "Show a disagreement ↗",
            on_click=next_disagreement,
            args=(disagreement_ids,),
            disabled=not disagreement_ids,
            width="stretch",
        )

    st.caption(
        f"{len(disagreement_ids):,} customers have different decisions "
        f"across strategies under the current settings."
    )

    customer = customer_table.loc[
        customer_table["customer_id"] == customer_id
    ].iloc[0]

    decision = customer["policy_C"]

    badge_class = "sv-target" if decision == "Target" else "sv-skip"

    value_class = (
        "sv-positive"
        if customer["expected_value"] > 0
        else "sv-negative"
    )

    segment = "Repeat buyer" if customer["is_repeat"] else "Single-order buyer"

    buyer_type = (
        "Wholesale proxy"
        if customer["is_wholesale"]
        else "Retail segment"
    )

    explanation = customer_explanation(customer, settings)

    break_even = customer["break_even_spend"]

    if np.isfinite(break_even):
        break_even_text = (
            f"Break-even spending is {money(break_even)} "
            f"under these assumptions."
        )
    else:
        break_even_text = (
            "There is no finite break-even spend under these assumptions."
        )

    decision_cards = []

    for policy, name in [
        ("A", "Recency"),
        ("B", "Churn risk"),
        ("C", "Expected value"),
    ]:
        result = customer[f"policy_{policy}"]

        result_class = (
            "sv-positive" if result == "Target" else "sv-negative"
        )

        decision_cards.append(
            f"""
            <div class="sv-decision">
                {name}
                <strong class="{result_class}">{result}</strong>
            </div>
            """
        )

    html(
        f"""
        <div class="sv-customer">

            <div class="sv-customer-header">

                <div class="sv-customer-name">
                    Customer {escape(customer_id)}
                </div>

                <div class="sv-badge {badge_class}">
                    {decision} · Expected value
                </div>

            </div>

            <div class="sv-meta">
                <span>{escape(str(customer['country']))}</span>
                <span>{segment}</span>
                <span>{buyer_type}</span>
                <span>{int(customer['recency_days'])} days since purchase</span>
            </div>

            <div class="sv-customer-stats">

                <div>
                    <div class="sv-stat">
                        {customer['churn_probability']:.1%}
                    </div>
                    <div class="sv-stat-label">
                        Predicted churn risk
                    </div>
                </div>

                <div>
                    <div class="sv-stat">
                        {money(customer['expected_spend'])}
                    </div>
                    <div class="sv-stat-label">
                        Expected spending
                    </div>
                </div>

                <div>
                    <div class="sv-stat {value_class}">
                        {money(customer['expected_value'], signed=True)}
                    </div>
                    <div class="sv-stat-label">
                        Expected net value
                    </div>
                </div>

            </div>

            <div class="sv-explanation">
                <strong>Why this decision?</strong><br>
                {explanation}
            </div>

            <div class="sv-formula">
                {customer['churn_probability']:.3%}
                × {settings['save_rate']:.0%} save rate
                × {settings['margin']:.0%} margin
                × {money(customer['expected_spend'])}
                − {money(settings['cost'])}
                ≈ <strong>{money(customer['expected_value'])}</strong>
                <br>
                {break_even_text}
            </div>

            <div class="sv-decisions">
                {''.join(decision_cards)}
            </div>

        </div>
        """
    )

    with st.expander("What actually happened to this customer?"):
        if customer["churn"] == 1:
            st.write(
                "This customer made no valid purchase during "
                "the following 90 days."
            )
        else:
            st.write(
                "This customer made a valid purchase during "
                "the following 90 days."
            )

        st.caption(
            "The observed outcome is revealed only for historical "
            "evaluation. It is never used to choose who receives an offer."
        )


def render_evidence():
    section(
        "04",
        "Behind the decision",
        "Inspect the model, the historical results and the "
        "assumptions behind this simulation.",
    )

    with st.expander("How well does the model predict churn?"):
        metrics = read_report("model_metrics.csv")

        final = metrics[
            metrics["cutoff"] == metrics["cutoff"].max()
        ].copy()

        st.markdown("**Final out-of-time evaluation**")

        display = final[[
            "model",
            "pr_auc",
            "roc_auc",
            "brier_score",
            "mean_prediction",
            "actual_churn_rate",
        ]].copy()

        display.columns = [
            "Model",
            "PR-AUC",
            "ROC-AUC",
            "Brier score",
            "Mean risk",
            "Actual churn",
        ]

        display["Mean risk"] = display["Mean risk"].map(
            lambda value: f"{value:.2%}"
        )

        display["Actual churn"] = display["Actual churn"].map(
            lambda value: f"{value:.2%}"
        )

        st.dataframe(
            display.round(4),
            hide_index=True,
            width="stretch",
        )

        st.write(
            "Logistic regression outperformed the recency baseline "
            "on PR-AUC, ROC-AUC and Brier score across all four "
            "evaluation windows."
        )

        st.caption(
            "Higher PR-AUC and ROC-AUC indicate better ranking. "
            "A lower Brier score indicates smaller probability errors."
        )

        st.markdown("**All evaluation windows**")

        st.dataframe(
            metrics[[
                "cutoff",
                "model",
                "test_customers",
                "pr_auc",
                "roc_auc",
                "brier_score",
            ]].round(4),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Can we trust the predicted probabilities?"):
        st.image(
            str(REPORT_DIR / "reliability.png"),
            width="stretch",
        )

        st.write(
            "The dashed line represents perfect calibration. "
            "Points below it indicate that predicted risk exceeds "
            "the observed churn rate."
        )

        st.warning(
            "The final model predicted an average churn risk of "
            "46.59%, while observed churn was 30.99%. "
            "Financial forecasts should therefore be interpreted cautiously."
        )

        st.caption(
            "The final September point above 90% predicted risk "
            "contains only one customer. Extreme bins can be unstable."
        )
    with st.expander("Who benefits from the campaign?"):
        render_slice_audit()

    with st.expander("How much does customer behaviour change over time?"):
        render_drift_analysis()

    with st.expander("How confident are we in the campaign profit?"):
        render_uncertainty_analysis()
        
    with st.expander("Did the strategy work across different seasons?"):
        historical = read_report("policy_backtest.csv")

        comparison = historical.pivot(
            index="cutoff",
            columns="strategy",
            values="net_profit",
        )

        st.markdown("**Historical simulated profit**")

        st.dataframe(
            comparison.round(2),
            width="stretch",
        )

        st.write(
            "Expected-value targeting produced the highest "
            "simulated profit in all four evaluation windows."
        )

        st.caption(
            "These historical results use the default $2,850 budget, "
            "$15 contact cost, 30% margin and 25% save rate. "
            "They remain fixed when the sliders change."
        )

    with st.expander("How was the data prepared?"):
        quality = read_report("data_quality.csv")

        st.write(
            "The original workbook contained 1,067,371 transaction "
            "lines across two worksheets. Exact overlap matching "
            "identified 22,523 duplicated lines."
        )

        st.dataframe(
            quality[[
                "status",
                "rows",
                "row_percent",
                "revenue_gbp",
            ]].round(3),
            hide_index=True,
            width="stretch",
        )

        st.write(
            "Customer refunds were matched against earlier purchases "
            "using customer, product and price. Partial returns were "
            "supported, and unmatched credits remained in net spending."
        )

        st.caption(
            "The final customer ledger contains 809,491 transaction "
            "lines and 5,939 identified customers."
        )

    with st.expander("Assumptions and limitations"):
        st.markdown(
            """
            **Customer activity**

            A customer is eligible after making at least one valid
            purchase in the previous 90 days. Churn means no valid
            purchase in the following 90 days.

            **Historical backtesting**

            Features are reconstructed using transactions available
            before each cutoff. Training outcomes must be complete
            before the next evaluation begins.

            **Customer value**

            Expected spending uses the previous 90 days of signed
            spending, with negative values floored at zero.

            **Cancellation handling**

            A refund can only affect a snapshot once it has occurred.
            Matching is approximate because original purchase references
            are not consistently available.

            **Currency**

            The source workbook records prices in GBP. For this
            simulation, one historical pound is treated as one
            scenario dollar without applying an exchange rate.

            **Campaign effectiveness**

            The save rate is an assumption. No randomised retention
            experiment is available to establish the causal effect
            of contacting customers.

            **Interpretation**

            Simulated profit describes historical outcomes under
            these assumptions. Future campaign results may differ.
            """
        )


def main():
    st.html(STYLE_PATH)

    data_path = RESULTS_DIR / "test_predictions.csv"

    if not data_path.exists():
        st.error(
            "The prediction file is missing. "
            "Run the modelling pipeline before starting the app."
        )
        st.stop()

    customers = load_customers(
        data_path,
        data_path.stat().st_mtime_ns,
    )

    render_header(customers)

    settings = campaign_controls()

    # Reuse the same policy engine used in the offline evaluation.
    summary, decisions = compare_policies(
        customers,
        **settings,
    )

    customer_table = build_customer_decisions(decisions)

    section(
        "02",
        "Where should the budget go?",
        "Compare the simulated financial outcomes on the same "
        "historical customer population.",
    )

    render_result(summary, settings, len(customers))

    render_comparison(summary)

    render_customer_explorer(customer_table, settings)

    render_evidence()

    html(
        f"""
        <div class="sv-footer">
            <strong>Second Visit.</strong>
            &nbsp; Customer retention analysis using
            <a href="https://archive.ics.uci.edu/dataset/502/online+retail+ii"
               target="_blank" rel="noopener noreferrer">
                UCI Online Retail II
            </a>
            &nbsp; · &nbsp;
            <a href="{REPOSITORY}"
               target="_blank" rel="noopener noreferrer">
                View source on GitHub ↗
            </a>
            <br>
            Historical campaign simulation · Educational project
        </div>
        """
    )


if __name__ == "__main__":
    main()