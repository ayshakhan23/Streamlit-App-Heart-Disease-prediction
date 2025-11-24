import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Load Saved Model & Scaler
# -----------------------------
@st.cache_resource
def load_model():
    model = pickle.load(open("log_model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

log_model, scaler = load_model()

st.title("❤️ Heart Attack Risk Prediction App (Pickle Model)")
st.write("This Streamlit app uses your saved Logistic Regression pickle file.")

# -----------------------------
# User Inputs
# -----------------------------
age = st.number_input("Age", 1, 120, 40)
sex = st.selectbox("Sex", ["Male", "Female"])
sex_encoded = 1 if sex == "Male" else 0

systolic = st.number_input("Systolic BP", 80, 250, 120)
diastolic = st.number_input("Diastolic BP", 40, 150, 80)

heart_rate = st.number_input("Heart Rate", 40, 200, 70)
cholesterol = st.number_input("Cholesterol", 100, 400, 180)

diabetes = st.selectbox("Diabetes (0 = No, 1 = Yes)", [0, 1])
family = st.selectbox("Family History (0 = No, 1 = Yes)", [0, 1])
smoking = st.selectbox("Smoking (0 = No, 1 = Yes)", [0, 1])
obesity = st.selectbox("Obesity (0 = No, 1 = Yes)", [0, 1])

# -----------------------------
# Prediction
# -----------------------------
if st.button("Predict"):
    user_data = np.array([[age, sex_encoded, systolic, diastolic, heart_rate,
                           cholesterol, diabetes, family, smoking, obesity]])

    user_scaled = scaler.transform(user_data)

    prediction = log_model.predict(user_scaled)[0]

    if prediction == 1:
        st.error("⚠️ High Risk of Heart Attack")
    else:
        st.success("💚 Low Risk of Heart Attack")
