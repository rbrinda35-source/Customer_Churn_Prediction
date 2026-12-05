import streamlit as st
import pandas as pd
import joblib

# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================
st.set_page_config(
    page_title="ChurnIQ | Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==================================================
# 2. CUSTOM UI STYLING
# ==================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 85% 5%, rgba(112, 82, 230, 0.16), transparent 28%),
            linear-gradient(135deg, #0b1020 0%, #10172a 55%, #111329 100%);
        color: #edf0ff;
    }

    [data-testid="stHeader"] {
        background: rgba(11, 16, 32, 0.65);
    }

    [data-testid="stSidebar"] {
        background: #0c1324;
        border-right: 1px solid rgba(164, 174, 220, 0.13);
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }

    h1, h2, h3 {
        font-family: 'Manrope', sans-serif !important;
        color: #f5f6ff !important;
        letter-spacing: -0.035em;
    }

    p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #b9c2dc;
    }

    .hero {
        padding: 1.8rem 2rem;
        border: 1px solid rgba(167, 155, 255, 0.22);
        border-radius: 22px;
        background: linear-gradient(
            115deg,
            rgba(91, 71, 180, 0.25),
            rgba(25, 37, 66, 0.72)
        );
        box-shadow: 0 18px 55px rgba(0, 0, 0, 0.18);
        margin-bottom: 1.5rem;
    }

    .eyebrow {
        color: #b9aaff;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }

    .hero-title {
        color: #ffffff;
        font-family: 'Manrope', sans-serif;
        font-size: clamp(2rem, 4vw, 3.15rem);
        font-weight: 800;
        line-height: 1.12;
        margin: 0;
    }

    .hero-copy {
        color: #c3cbe2;
        font-size: 1rem;
        margin-top: 0.75rem;
        max-width: 720px;
    }

    .section-kicker {
        color: #a99aff;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }

    div[data-testid="stForm"] {
        background: rgba(20, 29, 51, 0.72);
        border: 1px solid rgba(157, 171, 216, 0.15);
        border-radius: 20px;
        padding: 1.25rem 1.35rem 1.1rem;
    }

    div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stDownloadButton"] button {
        background: linear-gradient(90deg, #8067ed, #a06cf4);
        color: white;
        border: 0;
        border-radius: 11px;
        font-weight: 700;
        min-height: 2.8rem;
        box-shadow: 0 8px 24px rgba(128, 103, 237, 0.24);
    }

    div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stDownloadButton"] button:hover {
        border: 1px solid #c7baff;
        color: white;
        filter: brightness(1.08);
    }

    [data-testid="stMetric"] {
        background: rgba(27, 37, 64, 0.8);
        border: 1px solid rgba(157, 171, 216, 0.14);
        border-radius: 15px;
        padding: 1rem;
    }

    [data-testid="stMetricLabel"] {
        color: #bac4df !important;
    }

    [data-testid="stMetricValue"] {
        color: #ffffff !important;
    }

    .footer {
        color: #7885a8;
        text-align: center;
        font-size: 0.8rem;
        padding-top: 2rem;
    }

    hr {
        border-color: rgba(157, 171, 216, 0.16) !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==================================================
# 3. LOAD THE TRAINED MODEL
# ==================================================
@st.cache_resource
def load_model():
    return joblib.load("customer_churn_model.pkl")


try:
    model = load_model()
except Exception as error:
    st.error("The trained model could not be loaded.")
    st.exception(error)
    st.stop()

# ==================================================
# 4. SIDEBAR
# ==================================================
with st.sidebar:
    st.markdown("## 📊 ChurnIQ")
    st.caption("CUSTOMER RETENTION ANALYTICS")
    st.divider()

    st.markdown("### About this app")
    st.write(
        "ChurnIQ estimates whether a telecom customer may leave "
        "the service using their account, contract, billing and service details."
    )

    st.markdown("### How to use")
    st.write(
        "1. Complete the customer profile.\n"
        "2. Select **Predict customer churn**.\n"
        "3. Review the prediction, risk band and suggestions."
    )

    st.divider()
    st.markdown("### Risk display bands")
    st.write("🟢 Low: below 30%")
    st.write("🟠 Medium: 30% to 60%")
    st.write("🔴 High: above 60%")
    st.caption(
        "These are illustrative display bands, not validated business thresholds."
    )

    st.divider()
    st.caption("Built with Python · Scikit-learn · Streamlit")

# ==================================================
# 5. HERO HEADER
# ==================================================
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">AI-powered customer analytics</div>
        <div class="hero-title">Understand churn.<br>Strengthen retention.</div>
        <div class="hero-copy">
            Estimate customer churn probability from account, contract,
            billing and service information.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==================================================
# 6. CUSTOMER INPUT FORM
# ==================================================
st.markdown(
    '<div class="section-kicker">Customer profile</div>',
    unsafe_allow_html=True,
)
st.subheader("Enter customer information")
st.caption("Complete the fields below and submit the form to generate a prediction.")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3, gap="large")

    # Personal details
    with col1:
        st.markdown("#### 👤 Personal details")

        gender = st.selectbox("Gender", ["Male", "Female"])

        senior_citizen = st.selectbox(
            "Senior citizen",
            [0, 1],
            format_func=lambda value: "Yes" if value == 1 else "No",
        )

        partner = st.selectbox("Has a partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])

        tenure = st.slider(
            "Tenure (months)",
            min_value=0,
            max_value=72,
            value=12,
        )

    # Services
    with col2:
        st.markdown("#### 📡 Services")

        phone_service = st.selectbox("Phone service", ["Yes", "No"])

        multiple_lines = st.selectbox(
            "Multiple lines",
            ["Yes", "No", "No phone service"],
        )

        internet_service = st.selectbox(
            "Internet service",
            ["DSL", "Fiber optic", "No"],
        )

        online_security = st.selectbox(
            "Online security",
            ["Yes", "No", "No internet service"],
        )

        online_backup = st.selectbox(
            "Online backup",
            ["Yes", "No", "No internet service"],
        )

        device_protection = st.selectbox(
            "Device protection",
            ["Yes", "No", "No internet service"],
        )

        tech_support = st.selectbox(
            "Tech support",
            ["Yes", "No", "No internet service"],
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"],
        )

        streaming_movies = st.selectbox(
            "Streaming movies",
            ["Yes", "No", "No internet service"],
        )

    # Contract and billing
    with col3:
        st.markdown("#### 💳 Contract & billing")

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
        )

        paperless_billing = st.selectbox(
            "Paperless billing",
            ["Yes", "No"],
        )

        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

        monthly_charges = st.number_input(
            "Monthly charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=1.0,
        )

        total_charges = st.number_input(
            "Total charges ($)",
            min_value=0.0,
            max_value=10000.0,
            value=840.0,
            step=10.0,
        )

    st.markdown("---")
    predict_button = st.form_submit_button(
        "✨  Predict customer churn",
        use_container_width=True,
    )

# ==================================================
# 7. VALIDATE INPUTS AND RUN PREDICTION
# ==================================================
if predict_button:

    validation_errors = []

    # Check service combinations for logical consistency.
    if phone_service == "No" and multiple_lines != "No phone service":
        validation_errors.append(
            "If Phone service is No, Multiple lines must be No phone service."
        )

    if phone_service == "Yes" and multiple_lines == "No phone service":
        validation_errors.append(
            "If Phone service is Yes, choose Yes or No for Multiple lines."
        )

    internet_fields = [
        online_security,
        online_backup,
        device_protection,
        tech_support,
        streaming_tv,
        streaming_movies,
    ]

    if internet_service == "No" and any(
        value != "No internet service" for value in internet_fields
    ):
        validation_errors.append(
            "If Internet service is No, select No internet service "
            "for all internet-related services."
        )

    if internet_service != "No" and any(
        value == "No internet service" for value in internet_fields
    ):
        validation_errors.append(
            "If the customer has DSL or Fiber optic internet, choose Yes or No "
            "for each internet-related service."
        )

    if tenure == 0 and total_charges > 0:
        validation_errors.append(
            "For a customer with 0 months of tenure, Total charges should be 0."
        )

    if validation_errors:
        for error_message in validation_errors:
            st.error(error_message)
        st.stop()

    # Create a one-row DataFrame using the exact training feature names.
    input_data = pd.DataFrame(
        {
            "gender": [gender],
            "SeniorCitizen": [senior_citizen],
            "Partner": [partner],
            "Dependents": [dependents],
            "tenure": [tenure],
            "PhoneService": [phone_service],
            "MultipleLines": [multiple_lines],
            "InternetService": [internet_service],
            "OnlineSecurity": [online_security],
            "OnlineBackup": [online_backup],
            "DeviceProtection": [device_protection],
            "TechSupport": [tech_support],
            "StreamingTV": [streaming_tv],
            "StreamingMovies": [streaming_movies],
            "Contract": [contract],
            "PaperlessBilling": [paperless_billing],
            "PaymentMethod": [payment_method],
            "MonthlyCharges": [monthly_charges],
            "TotalCharges": [total_charges],
        }
    )

    try:
        # One customer is submitted, so [0] extracts that customer's result.
        prediction = model.predict(input_data)[0]

        # predict_proba returns one probability per model class.
        probabilities = model.predict_proba(input_data)[0]
        model_classes = list(model.classes_)

        if 1 not in model_classes:
            st.error(
                "The saved model does not contain class 1 (Churn = Yes). "
                "Please check the model that was saved."
            )
            st.stop()

        churn_probability = float(
            probabilities[model_classes.index(1)] * 100
        )
        stay_probability = 100.0 - churn_probability

        # ==================================================
        # 8. RISK CLASSIFICATION
        # ==================================================
        if churn_probability < 30:
            risk_level = "Low"
            risk_message = "Lower estimated churn risk"
            risk_color = "success"
        elif churn_probability <= 60:
            risk_level = "Medium"
            risk_message = "Moderate estimated churn risk"
            risk_color = "warning"
        else:
            risk_level = "High"
            risk_message = "Higher estimated churn risk"
            risk_color = "error"

        # ==================================================
        # 9. PREDICTION RESULTS
        # ==================================================
        st.divider()
        st.markdown(
            '<div class="section-kicker">Prediction output</div>',
            unsafe_allow_html=True,
        )
        st.subheader("Customer churn assessment")

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Churn probability",
            f"{churn_probability:.2f}%",
        )
        metric2.metric(
            "Stay probability",
            f"{stay_probability:.2f}%",
        )
        metric3.metric(
            "Model prediction",
            "Churn" if prediction == 1 else "Stay",
        )

        st.markdown("#### Churn risk classification")
        risk_col1, risk_col2 = st.columns([1, 3])

        with risk_col1:
            if risk_color == "success":
                st.success(f"🟢 {risk_level} risk")
            elif risk_color == "warning":
                st.warning(f"🟠 {risk_level} risk")
            else:
                st.error(f"🔴 {risk_level} risk")

        with risk_col2:
            st.caption(risk_message)
            st.caption(
                "Display bands: Low < 30%, Medium 30–60%, High > 60%. "
                "These are illustrative app thresholds, not validated business cutoffs."
            )

        if prediction == 1:
            st.error("⚠️ This customer is predicted to churn.")
            st.write(
                "The model classifies this customer as a potential churner. "
                "A retention team could review their experience and consider "
                "appropriate support."
            )
        else:
            st.success("✅ This customer is predicted to stay.")
            st.write(
                "The model classifies this customer as more likely to remain "
                "with the service."
            )

        st.markdown("#### Churn probability")
        st.progress(
            min(max(int(round(churn_probability)), 0), 100)
        )
        st.caption(
            f"{churn_probability:.2f}% estimated probability of churn. "
            "This is a model estimate, not a guarantee."
        )

        # ==================================================
        # 10. RULE-BASED RETENTION SUGGESTIONS
        # ==================================================
        st.divider()
        st.markdown("#### 💡 Customer retention suggestions")

        suggestions = []

        if contract == "Month-to-month":
            suggestions.append(
                "**Review contract options:** explain the benefits of "
                "one-year or two-year plans, without pressuring the customer."
            )

        if tenure < 12:
            suggestions.append(
                "**Support early engagement:** consider a welcome check-in "
                "or onboarding guidance for this newer customer."
            )

        if tech_support == "No" and internet_service != "No":
            suggestions.append(
                "**Highlight technical support:** explain the support options "
                "available if the customer needs help."
            )

        if online_security == "No" and internet_service != "No":
            suggestions.append(
                "**Review security needs:** provide clear information about "
                "available online security services."
            )

        if payment_method == "Electronic check":
            suggestions.append(
                "**Offer payment flexibility:** explain available payment "
                "methods, including automatic payment options."
            )

        if monthly_charges >= 80:
            suggestions.append(
                "**Review the bill:** check whether the current plan and "
                "add-on services still match the customer's needs."
            )

        if suggestions:
            for suggestion in suggestions:
                st.markdown(f"- {suggestion}")
        else:
            st.info(
                "No profile-based suggestions were triggered by the current "
                "rules. Continue providing consistent customer support."
            )

        st.caption(
            "Suggestions are rule-based prompts derived from selected profile "
            "fields. They are not generated by the ML model and should be "
            "reviewed by a retention team."
        )

        # ==================================================
        # 11. CUSTOMER PROFILE DETAILS
        # ==================================================
        with st.expander("View customer details used for this prediction"):
            st.dataframe(
                input_data,
                use_container_width=True,
                hide_index=True,
            )

        # ==================================================
        # 12. DOWNLOAD PREDICTION SUMMARY
        # ==================================================
        result_data = input_data.copy()
        result_data["Predicted_Churn"] = (
            "Yes" if prediction == 1 else "No"
        )
        result_data["Churn_Probability_Percent"] = round(
            churn_probability, 2
        )
        result_data["Stay_Probability_Percent"] = round(
            stay_probability, 2
        )
        result_data["Risk_Level"] = risk_level

        csv_data = result_data.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇️ Download prediction report (CSV)",
            data=csv_data,
            file_name="customer_churn_prediction.csv",
            mime="text/csv",
            use_container_width=True,
        )

    except Exception as error:
        st.error("Something went wrong while generating the prediction.")
        st.exception(error)

else:
    st.info(
        "👆 Enter a customer profile above and select "
        "**Predict customer churn** to see the result."
    )

# ==================================================
# 13. FOOTER
# ==================================================
st.markdown(
    """
    <div class="footer">
        ChurnIQ · Built with Python, Scikit-learn and Streamlit<br>
        Predictions are estimates and should support—not replace—business judgment.
    </div>
    """,
    unsafe_allow_html=True,
)
