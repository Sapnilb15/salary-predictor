import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="💰 CS Salary Predictor", layout="centered")

# Load model and encoders
@st.cache_resource
def load_model():
    model = joblib.load("model/salary_model.pkl")
    le_dict = joblib.load("model/label_encoders.pkl")
    feature_names = joblib.load("model/feature_names.pkl")
    return model, le_dict, feature_names

model, le_dict, feature_names = load_model()

st.title("💰 CS Salary Predictor")
st.subheader("Find out what you should earn in tech")
st.markdown("---")

col1, col2 = st.columns(2)

with col1:
    work_year = st.selectbox("Work Year", [2020, 2021, 2022, 2023, 2024])
    experience_level = st.selectbox("Experience Level",
        list(le_dict['experience_level'].classes_),
        format_func=lambda x: {"EN": "EN - Entry Level", "MI": "MI - Mid Level",
                                "SE": "SE - Senior", "EX": "EX - Executive"}.get(x, x))
    job_title = st.selectbox("Job Title", sorted(le_dict['job_title'].classes_))

with col2:
    employee_residence = st.selectbox("Your Location", sorted(le_dict['employee_residence'].classes_))
    company_location = st.selectbox("Company Location", sorted(le_dict['company_location'].classes_))
    company_size = st.selectbox("Company Size",
        list(le_dict['company_size'].classes_),
        format_func=lambda x: {"S": "S - Small", "M": "M - Medium", "L": "L - Large"}.get(x, x))

remote_ratio = st.select_slider("Remote Work %", options=[0, 50, 100],
    format_func=lambda x: {0: "🏢 On-site (0%)", 50: "🏠🏢 Hybrid (50%)", 100: "🏠 Full Remote (100%)"}.get(x))

st.markdown("---")

if st.button("🚀 Predict My Salary", use_container_width=True):
    try:
        features = {
            "work_year": work_year,
            "experience_level": le_dict['experience_level'].transform([experience_level])[0],
            "job_title": le_dict['job_title'].transform([job_title])[0],
            "employee_residence": le_dict['employee_residence'].transform([employee_residence])[0],
            "remote_ratio": remote_ratio,
            "company_location": le_dict['company_location'].transform([company_location])[0],
            "company_size": le_dict['company_size'].transform([company_size])[0],
        }

        input_df = pd.DataFrame([features])[feature_names]
        prediction = model.predict(input_df)[0]

        low = prediction * 0.85
        high = prediction * 1.15

        st.success("✅ Prediction Complete!")
        col1, col2, col3 = st.columns(3)
        col1.metric("Low Estimate", f"${low:,.0f}")
        col2.metric("Predicted Salary", f"${prediction:,.0f}", delta="Most likely")
        col3.metric("High Estimate", f"${high:,.0f}")

        st.markdown("---")
        st.caption("💡 Salary range represents ±15% of predicted value based on market variation.")

    except Exception as e:
        st.error(f"Error: {str(e)}")
