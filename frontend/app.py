import streamlit as st
import requests

st.set_page_config(page_title="💰 CS Salary Predictor", layout="centered")

st.title("💰 CS Salary Predictor")
st.subheader("Find out what you should earn in tech")
st.markdown("---")

# Fetch options from API
@st.cache_data
def get_options():
    try:
        r = requests.get("http://127.0.0.1:8000/options")
        return r.json()
    except:
        return None

options = get_options()

if options is None:
    st.error("❌ Cannot connect to API. Make sure the backend is running!")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    work_year = st.selectbox("Work Year", [2020, 2021, 2022, 2023, 2024])
    experience_level = st.selectbox("Experience Level", options["experience_levels"],
        format_func=lambda x: {"EN": "EN - Entry Level", "MI": "MI - Mid Level",
                                "SE": "SE - Senior", "EX": "EX - Executive"}.get(x, x))
    job_title = st.selectbox("Job Title", sorted(options["job_titles"]))

with col2:
    employee_residence = st.selectbox("Your Location", sorted(options["locations"]))
    company_location = st.selectbox("Company Location", sorted(options["locations"]))
    company_size = st.selectbox("Company Size", options["company_sizes"],
        format_func=lambda x: {"S": "S - Small", "M": "M - Medium", "L": "L - Large"}.get(x, x))

remote_ratio = st.select_slider("Remote Work %", options=[0, 50, 100],
    format_func=lambda x: {0: "🏢 On-site (0%)", 50: "🏠🏢 Hybrid (50%)", 100: "🏠 Full Remote (100%)"}.get(x))

st.markdown("---")

if st.button("🚀 Predict My Salary", use_container_width=True):
    payload = {
        "work_year": work_year,
        "experience_level": experience_level,
        "job_title": job_title,
        "employee_residence": employee_residence,
        "remote_ratio": remote_ratio,
        "company_location": company_location,
        "company_size": company_size
    }

    with st.spinner("Predicting..."):
        r = requests.post("http://127.0.0.1:8000/predict", json=payload)
        result = r.json()

    if "error" in result:
        st.error(f"Error: {result['error']}")
    else:
        st.success("✅ Prediction Complete!")

        col1, col2, col3 = st.columns(3)
        col1.metric("Low Estimate", result["low_estimate"])
        col2.metric("Predicted Salary", result["predicted_salary"], delta="Most likely")
        col3.metric("High Estimate", result["high_estimate"])

        st.markdown("---")
        st.caption("💡 Salary range represents ±15% of the predicted value based on market variation.")
