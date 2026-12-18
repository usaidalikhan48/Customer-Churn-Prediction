
import streamlit as st
import joblib
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(BASE_DIR / "models" / "churn_model.pkl")
preprocessor = joblib.load(BASE_DIR / "models" / "preprocessor.pkl")

st.title("Customer Churn Prediction")
st.write("Analyze customer details and predict whether they are likely to leave the service.")

st.sidebar.title("About the Project")
st.sidebar.write("This application uses a Machine Learning model to predict customer churn.")
st.sidebar.write("Model: Balanced Logistic Regression")

st.divider()

st.subheader("Customer Information")

with st.form("customer_form"):

    st.markdown("### Personal Details")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])

    with col2:
        senior_citizen = st.selectbox("Senior Citizen", [0, 1])

    with col3:
        partner = st.selectbox("Has Partner?", ["Yes", "No"])

    dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

    st.divider()

    st.markdown("### Services")

    col1, col2 = st.columns(2)

    with col1:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])

    with col2:
        online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])

    col1, col2 = st.columns(2)

    with col1:
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])

    with col2:
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])

    st.divider()

    st.markdown("### Account Information")

    col1, col2 = st.columns(2)

    with col1:
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])

    with col2:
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
            value=500.0
        )

    submitted = st.form_submit_button("Predict Customer Churn", use_container_width=True)

if submitted:

    customer_data = pd.DataFrame({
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

    processed_data = preprocessor.transform(customer_data)
    prediction = model.predict(processed_data)
    probabilities = model.predict_proba(processed_data)

    churn_probability = probabilities[0][1] * 100
    stay_probability = probabilities[0][0] * 100

    st.divider()
    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Churn Probability", f"{churn_probability:.2f}%")

    with col2:
        st.metric("Stay Probability", f"{stay_probability:.2f}%")

    st.progress(float(churn_probability / 100))

    if prediction[0] == 1:
        st.error("Customer is likely to Churn!")
    else:
        st.success("Customer is likely to Stay!")
