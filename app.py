import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# 1. Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="ChurnIQ | Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------
# 2. Custom styling
# --------------------------------------------------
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
        padding-top: 2.2rem;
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
        padding: 1.7rem 1.9rem;
        border: 1px solid rgba(167, 155, 255, 0.22);
        border-radius: 22px;
        background: linear-gradient(115deg, rgba(91, 71, 180, 0.25), rgba(25, 37, 66, 0.72));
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

    .panel {
        background: rgba(21, 30, 53, 0.78);
        border: 1px solid rgba(157, 171, 216, 0.14);
        border-radius: 18px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }

    .result-card {
        background: linear-gradient(135deg, rgba(42, 50, 88, 0.88), rgba(28, 35, 64, 0.92));
        border: 1px solid rgba(170, 157, 255, 0.25);
        border-radius: 20px;
        padding: 1.4rem 1.5rem;
        min-height: 170px;
    }

    .result-label {
        color: #b9c2dc;
        font-size: 0.85rem;
        font-weight: 600;
    }

    .result-value {
        color: #ffffff;
        font-family: 'Manrope', sans-serif;
        font-size: 2.4rem;
        font-weight: 800;
        line-height: 1.2;
        margin-top: 0.45rem;
    }

    .result-note {
        color: #b9c2dc;
        font-size: 0.85rem;
        margin-top: 0.45rem;
    }

    div[data-testid="stForm"] {
        background: rgba(20, 29, 51, 0.72);
        border: 1px solid rgba(157, 171, 216, 0.15);
        border-radius: 20px;
        padding: 1.25rem 1.35rem 1.1rem;
    }

    div[data-testid="stFormSubmitButton"] button,
    div[data-testid="stButton"] button {
        background: linear-gradient(90deg, #8067ed, #a06cf4);
        color: white;
        border: 0;
        border-radius: 11px;
        font-weight: 700;
        min-height: 2.8rem;
        box-shadow: 0 8px 24px rgba(128, 103, 237, 0.24);
    }

    div[data-testid="stFormSubmitButton"] button:hover,
    div[data-testid="stButton"] button:hover {
        border: 1px solid #c7baff;
        color: white;
        filter: brightness(1.08);
    }

    div[data-testid="stSelectbox"] > div > div,
    div[data-testid="stNumberInput"] > div > div,
    div[data-testid="stSlider"] {
        border-radius: 10px;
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

# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load("customer_churn_model.pkl")


try:
    model = load_model()
except Exception as error:
    st.error("The trained model could not be loaded.")
    st.exception(error)
    st.stop()

# --------------------------------------------------
# 4. Sidebar
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 📊 ChurnIQ")
    st.caption("CUSTOMER RETENTION ANALYTICS")
    st.divider()
    st.markdown("### About this app")
    st.write(
        "Enter a telecom customer's service and account details "
        "to estimate their likelihood of leaving."
    )
    st.markdown("### How to use")
    st.write(
        "1. Complete the customer profile.\n"
        "2. Select **Predict churn**.\n"
        "3. Review the model's prediction and probability."
    )
    st.divider()
    st.caption("Machine Learning • Customer Analytics")

# --------------------------------------------------
# 5. Hero header
# --------------------------------------------------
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

# --------------------------------------------------
# 6. Customer input form
# --------------------------------------------------
st.markdown('<div class="section-kicker">Customer profile</div>', unsafe_allow_html=True)
st.subheader("Enter customer information")
st.caption("Complete the fields below, then run the prediction.")

with st.form("customer_form"):
    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("#### 👤 Personal details")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        partner = st.selectbox("Has a partner?", ["Yes", "No"])
        dependents = st.selectbox("Has dependents?", ["Yes", "No"])
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=12)

    with col2:
        st.markdown("#### 📡 Services")
        phone_service = st.selectbox("Phone service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming movies", ["Yes", "No", "No internet service"])

    with col3:
        st.markdown("#### 💳 Contract & billing")
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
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
            "Monthly charges ($)", min_value=0.0, max_value=200.0, value=70.0, step=1.0
        )
        total_charges = st.number_input(
            "Total charges ($)", min_value=0.0, max_value=10000.0, value=840.0, step=10.0
        )

    st.markdown("---")
    predict_button = st.form_submit_button(
        "✨  Predict customer churn",
        use_container_width=True,
    )

# --------------------------------------------------
# 7. Prepare input and predict
# --------------------------------------------------
if predict_button:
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
        prediction = model.predict(input_data)[0]

        # Get the probability belonging to class 1 (Churn = Yes).
        probabilities = model.predict_proba(input_data)[0]
        model_classes = list(model.classes_)

        if 1 not in model_classes:
            st.error(
                "This saved model does not contain class 1 (churn). "
                "Please check which model was saved."
            )
            st.stop()

        churn_probability = float(probabilities[model_classes.index(1)] * 100)
        stay_probability = 100 - churn_probability

        st.divider()
        st.markdown('<div class="section-kicker">Prediction output</div>', unsafe_allow_html=True)
        st.subheader("Customer churn assessment")

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Churn probability", f"{churn_probability:.2f}%")
        metric2.metric("Stay probability", f"{stay_probability:.2f}%")
        metric3.metric("Model prediction", "Churn" if prediction == 1 else "Stay")

        if prediction == 1:
            st.error("⚠️ This customer is predicted to churn.")
            st.write(
                "The model classifies this customer as a potential churner. "
                "A retention team could review their experience and consider appropriate support."
            )
        else:
            st.success("✅ This customer is predicted to stay.")
            st.write(
                "The model classifies this customer as more likely to remain with the service."
            )

        st.markdown("#### Churn probability")
        st.progress(min(max(int(round(churn_probability)), 0), 100))
        st.caption(
            f"{churn_probability:.2f}% estimated probability of churn. "
            "This is a model estimate, not a guarantee."
        )

        with st.expander("View customer details used for this prediction"):
            st.dataframe(input_data, use_container_width=True, hide_index=True)

    except Exception as error:
        st.error("Something went wrong while generating the prediction.")
        st.exception(error)

else:
    st.info("👆 Enter a customer profile above and select **Predict customer churn** to see the result.")

# --------------------------------------------------
# 8. Footer
# --------------------------------------------------
st.markdown(
    """
    <div class="footer">
        ChurnIQ · Built with Python, Scikit-learn and Streamlit<br>
        Predictions are estimates and should support—not replace—business judgment.
    </div>
    """,
    unsafe_allow_html=True,
)
