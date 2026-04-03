"""
Streamlit UI for term deposit subscription prediction.

Run from project root: streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

# Project root on path for `import src.*`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ALL_FEATURES  # noqa: E402
from src.predict import load_model, predict_subscription  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Cached model load (singleton per session)
@st.cache_resource
def get_model():
    try:
        return load_model()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()


def main():
    st.set_page_config(
        page_title="Term Deposit Predictor",
        page_icon="🏦",
        layout="centered",
    )
    st.title("Bank Marketing — Term Deposit Subscription")
    st.markdown(
        "Enter client and campaign attributes. The model predicts whether the client "
        "will subscribe (**Yes** / **No**) to a term deposit."
    )

    model = get_model()

    with st.form("prediction_form"):
        st.subheader("Client & campaign inputs")
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=41)
            balance = st.number_input("Account balance (€)", value=1000, step=100)
            day = st.slider("Day of month (last contact)", 1, 31, 15)
            duration = st.number_input(
                "Call duration (seconds)",
                min_value=0,
                value=200,
                help="Strong predictor in historical data; realistic values only.",
            )
            campaign = st.number_input(
                "Contacts in this campaign",
                min_value=1,
                value=1,
            )
            pdays = st.number_input(
                "Days since previous campaign (-1 = not contacted)",
                min_value=-1,
                value=-1,
            )
            previous = st.number_input(
                "Number of contacts before this campaign",
                min_value=0,
                value=0,
            )

        with col2:
            job = st.selectbox(
                "Job",
                [
                    "admin.",
                    "unknown",
                    "management",
                    "technician",
                    "entrepreneur",
                    "blue-collar",
                    "retired",
                    "services",
                    "self-employed",
                    "student",
                    "unemployed",
                    "housemaid",
                ],
            )
            marital = st.selectbox(
                "Marital status",
                ["married", "single", "divorced"],
            )
            education = st.selectbox(
                "Education",
                ["unknown", "primary", "secondary", "tertiary"],
            )
            default = st.selectbox("Credit in default?", ["no", "yes"])
            housing = st.selectbox("Housing loan?", ["yes", "no"])
            loan = st.selectbox("Personal loan?", ["yes", "no"])
            contact = st.selectbox(
                "Contact type",
                ["unknown", "cellular", "telephone"],
            )
            month = st.selectbox(
                "Last contact month",
                [
                    "jan",
                    "feb",
                    "mar",
                    "apr",
                    "may",
                    "jun",
                    "jul",
                    "aug",
                    "sep",
                    "oct",
                    "nov",
                    "dec",
                ],
            )
            poutcome = st.selectbox(
                "Outcome of previous campaign",
                ["unknown", "failure", "other", "success"],
            )

        submitted = st.form_submit_button("Predict subscription")

    if submitted:
        row = {
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "duration": duration,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome,
        }
        # Validate feature completeness
        try:
            assert set(row.keys()) == set(ALL_FEATURES)
            label, proba = predict_subscription(model, row)
            st.success(f"**Prediction: {label}**")
            st.metric("Estimated P(subscribe = Yes)", f"{proba:.2%}")
            st.caption(
                "This is a machine learning estimate based on historical campaign data; "
                "use for demonstration only."
            )
        except Exception as e:
            logger.exception("Prediction failed")
            st.error(f"Prediction failed: {e}")


if __name__ == "__main__":
    main()
