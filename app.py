"""
Interactive demo. Run with:
    streamlit run app.py
"""

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")

st.title("🎓 Student Performance Predictor")
st.write("Predict a student's final score based on study habits, attendance, homework, and participation.")

model_name = st.selectbox(
    "Model",
    ["random_forest", "linear_regression", "gradient_boosting"],
    format_func=lambda x: x.replace("_", " ").title(),
)

col1, col2 = st.columns(2)
with col1:
    study_hours = st.slider("Study Hours / Week", 0.0, 14.0, 5.0)
    attendance = st.slider("Attendance (%)", 0.0, 100.0, 80.0)
with col2:
    homework = st.slider("Homework Score (%)", 0.0, 100.0, 75.0)
    participation = st.slider("Participation Score (%)", 0.0, 100.0, 70.0)

if st.button("Predict Score", type="primary"):
    try:
        model = joblib.load(f"models/{model_name}.joblib")
        X = pd.DataFrame([{
            "study_hours": study_hours,
            "attendance": attendance,
            "homework": homework,
            "participation": participation,
        }])
        prediction = model.predict(X)[0]
        st.success(f"Predicted Final Score: **{prediction:.2f} / 100**")
    except FileNotFoundError:
        st.error("Model file not found. Run `python main.py` first to train and save the models.")
