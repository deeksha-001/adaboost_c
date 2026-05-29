import streamlit as st
import pandas as pd
import joblib

model = joblib.load(
    "models/adaboost_classifier.pkl"
)

label_encoders = joblib.load(
    "models/label_encoders.pkl"
)

training_columns = joblib.load(
    "models/training_columns.pkl"
)

st.set_page_config(
    page_title="Loan Approval Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Loan Approval Prediction System")

st.markdown(
    "Predict loan approval using AdaBoost Classifier"
)

st.divider()

col1, col2 = st.columns(2)

with col1:

    Gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    Married = st.selectbox(
        "Married",
        ["Yes", "No"]
    )

    Dependents = st.selectbox(
        "Dependents",
        ["0", "1", "2", "3+"]
    )

    Education = st.selectbox(
        "Education",
        ["Graduate", "Not Graduate"]
    )

    Self_Employed = st.selectbox(
        "Self Employed",
        ["Yes", "No"]
    )

    ApplicantIncome = st.number_input(
        "Applicant Income",
        0,
        100000,
        5000
    )

with col2:

    CoapplicantIncome = st.number_input(
        "Coapplicant Income",
        0,
        100000,
        0
    )

    LoanAmount = st.number_input(
        "Loan Amount",
        0,
        1000,
        120
    )

    Loan_Amount_Term = st.selectbox(
        "Loan Amount Term",
        [12,36,60,84,120,180,240,300,360,480]
    )

    Credit_History = st.selectbox(
        "Credit History",
        [1,0]
    )

    Property_Area = st.selectbox(
        "Property Area",
        ["Urban", "Rural", "Semiurban"]
    )

input_data = {
    "Gender": Gender,
    "Married": Married,
    "Dependents": Dependents,
    "Education": Education,
    "Self_Employed": Self_Employed,
    "ApplicantIncome": ApplicantIncome,
    "CoapplicantIncome": CoapplicantIncome,
    "LoanAmount": LoanAmount,
    "Loan_Amount_Term": Loan_Amount_Term,
    "Credit_History": Credit_History,
    "Property_Area": Property_Area
}

input_df = pd.DataFrame([input_data])

categorical_cols = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

for col in categorical_cols:

    le = label_encoders[col]

    input_df[col] = le.transform(input_df[col])

input_df = input_df[training_columns]

if st.button("Predict Loan Status"):

    prediction = model.predict(input_df)

    result = label_encoders["Loan_Status"].inverse_transform(
        prediction
    )

    if result[0] == "Y":

        st.success(
            "✅ Loan Approved"
        )

    else:

        st.error(
            "❌ Loan Rejected"
        )