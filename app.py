import streamlit as st
import pandas as pd
import joblib

# Load Model
bundle = joblib.load("models/loan_model_bundle.pkl")

model = bundle["model"]
scaler = bundle["scaler"]
feature_columns = bundle["feature_columns"]

# Page Configuration
st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="centered"
)

st.title("🏦 Loan Approval Prediction System")
st.write("Enter applicant details to predict loan approval.")

# Input Fields
gender = st.selectbox("Gender", ["Male", "Female"])
married = st.selectbox("Married", ["Yes", "No"])
dependents = st.selectbox("Dependents", ["0", "1", "2", "3+"])
education = st.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.selectbox("Self Employed", ["Yes", "No"])

applicant_income = st.number_input("Applicant Income", min_value=0, value=5000)
coapplicant_income = st.number_input("Coapplicant Income", min_value=0, value=0)
loan_amount = st.number_input("Loan Amount", min_value=1, value=150)
loan_term = st.number_input("Loan Term (Months)", min_value=1, value=360)
credit_history = st.selectbox("Credit History", [1.0, 0.0])
property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

if st.button("Predict Loan Status"):

    gender_value = 1 if gender == "Male" else 0
    married_value = 1 if married == "Yes" else 0
    education_value = 0 if education == "Graduate" else 1
    self_employed_value = 1 if self_employed == "Yes" else 0
    dependents_value = 3 if dependents == "3+" else int(dependents)

    property_mapping = {
        "Rural": 0,
        "Semiurban": 1,
        "Urban": 2
    }

    input_data = pd.DataFrame([{
        "Gender": gender_value,
        "Married": married_value,
        "Dependents": dependents_value,
        "Education": education_value,
        "Self_Employed": self_employed_value,
        "ApplicantIncome": applicant_income,
        "CoapplicantIncome": coapplicant_income,
        "LoanAmount": loan_amount,
        "Loan_Amount_Term": loan_term,
        "Credit_History": credit_history,
        "Property_Area": property_mapping[property_area]
    }])

    input_data = input_data[feature_columns]

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)[0]

    if prediction == 1:
        st.success("Loan Approved! 🎉")
    else:
        st.error("Loan Rejected! ❌")