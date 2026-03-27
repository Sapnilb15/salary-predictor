from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd

app = FastAPI(title="Salary Predictor API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and encoders
model = joblib.load("model/salary_model.pkl")
le_dict = joblib.load("model/label_encoders.pkl")
feature_names = joblib.load("model/feature_names.pkl")

class JobInput(BaseModel):
    work_year: int
    experience_level: str    # EN, MI, SE, EX
    job_title: str
    employee_residence: str  # US, GB, CA etc.
    remote_ratio: int        # 0, 50, 100
    company_location: str    # US, GB, CA etc.
    company_size: str        # S, M, L

@app.get("/")
def root():
    return {"message": "Salary Predictor API is running!"}

@app.get("/options")
def get_options():
    return {
        "experience_levels": list(le_dict['experience_level'].classes_),
        "job_titles": list(le_dict['job_title'].classes_),
        "locations": list(le_dict['employee_residence'].classes_),
        "company_sizes": list(le_dict['company_size'].classes_)
    }

@app.post("/predict")
def predict_salary(job: JobInput):
    try:
        features = {
            "work_year": job.work_year,
            "experience_level": le_dict['experience_level'].transform([job.experience_level])[0],
            "job_title": le_dict['job_title'].transform([job.job_title])[0],
            "employee_residence": le_dict['employee_residence'].transform([job.employee_residence])[0],
            "remote_ratio": job.remote_ratio,
            "company_location": le_dict['company_location'].transform([job.company_location])[0],
            "company_size": le_dict['company_size'].transform([job.company_size])[0],
        }

        input_df = pd.DataFrame([features])[feature_names]
        prediction = model.predict(input_df)[0]

        return {
            "predicted_salary": f"${prediction:,.0f}",
            "low_estimate": f"${prediction * 0.85:,.0f}",
            "high_estimate": f"${prediction * 1.15:,.0f}",
            "raw_value": round(float(prediction), 2)
        }
    except ValueError as e:
        return {"error": f"Invalid input value: {str(e)}"}
