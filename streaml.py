import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load artifacts
model = joblib.load("financial_model.pkl")
encoders = joblib.load("encoders.pkl")
feature_columns = joblib.load("features.pkl")

st.title("Financial Inclusion Predictor")

# ==============================
# USER INPUTS (ADAPT BASED ON DATASET)
# ==============================
age = st.number_input("Age of Respondent", 18, 100)
household_size = st.number_input("Household Size", 1, 20)
gender = st.selectbox("Gender", ["Male", "Female"])

# ==============================
# ENCODING FUNCTION
# ==============================
def encode_input(value, column):
    if column in encoders:
        le = encoders[column]
        try:
            return le.transform([value])[0]
        except:
            return 0
    return value

# Encode categorical values
gender_encoded = encode_input(gender, "gender_of_respondent")

# ==============================
# BUILD FULL FEATURE VECTOR (FIXES YOUR ERROR)
# ==============================
input_data = {col: 0 for col in feature_columns}

input_data["age_of_respondent"] = age
input_data["household_size"] = household_size
input_data["gender_of_respondent"] = gender_encoded

input_df = pd.DataFrame([input_data])

# ==============================
# PREDICTION
# ==============================
if st.button("Predict"):
    prediction = model.predict(input_df)

    if prediction[0] == 1:
        st.success("✅ Likely to have a bank account")
    else:
        st.error("❌ Unlikely to have a bank account")

