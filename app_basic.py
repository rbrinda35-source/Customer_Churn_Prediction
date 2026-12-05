
import streamlit as st
import pandas as pd
import joblib

# --------------------------------
# 1. Load trained machine learning model
# --------------------------------

model = joblib.load("customer_churn_model.pkl")


# --------------------------------
# 2. Configure Streamlit page
# --------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer is likely to leave the service."
)

st.divider()


# --------------------------------
# 3. Customer Input Form
# --------------------------------

st.subheader("Enter Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    # Column 1
    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.slider(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            value=12
        )

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

    # Column 2
    with col2:

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    # Column 3
    with col3:

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            max_value=200.0,
            value=70.0
        )

        total_charges = st.number_input(
            "Total Charges",
            min_value=0.0,
            max_value=10000.0,
            value=840.0
        )

    # Submit button
    predict_button = st.form_submit_button(
        "🔍 Predict Customer Churn"
    )


# --------------------------------
# 4. Prepare Input Data
# --------------------------------

if predict_button:

    input_data = pd.DataFrame({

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

        "TotalCharges": [total_charges]

    })


    # --------------------------------
    # 5. Make Prediction
    # --------------------------------

    prediction = model.predict(input_data)[0] # as we predict for a single customer, we take the first element of the array

    probabilities = model.predict_proba(input_data)[0]

    churn_probability = probabilities[
        list(model.classes_).index(1)
    ] * 100

    print("Prediction:", prediction)
    print("Model classes:", model.classes_)
    print("Probabilities:", probabilities)

    st.subheader("Churn Risk Level")

    st.progress(int(churn_probability))

    st.caption(f"{churn_probability:.2f}% probability of churn")

    # --------------------------------
    # 6. Display Results
    # --------------------------------

    st.divider()

    st.subheader("Prediction Result")

    st.metric(
        "Churn Probability",
        f"{churn_probability:.2f}%"
    )

    if prediction == 1:

        st.error(
            "⚠️ This customer is likely to churn!"
        )

        st.write(
            "Consider taking steps to improve customer retention."
        )

    else:

        st.success(
            "✅ This customer is likely to stay."
        )

        st.write(
            "The model predicts a lower risk of customer churn."
        )
