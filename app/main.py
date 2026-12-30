import streamlit as st


st.set_page_config(
    page_title="Second Visit",
    page_icon="↗",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container {
            max-width: 1100px;
            padding-top: 4rem;
        }

        .eyebrow {
            color: #176B60;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 2px;
            text-transform: uppercase;
        }

        .headline {
            font-family: Georgia, serif;
            font-size: clamp(42px, 7vw, 72px);
            line-height: 1.1;
            margin: 14px 0;
            letter-spacing: -2px;
        }

        .intro {
            color: #586561;
            font-size: 18px;
            max-width: 600px;
            line-height: 1.6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="eyebrow">Retail retention planner</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="headline">Second Visit.</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="intro">
        Which customers are worth bringing back?
        Explore how purchase history, churn risk and a limited
        campaign budget shape that decision.
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

st.subheader("Campaign planner")

st.caption("Analysis in progress · UCI Online Retail II")