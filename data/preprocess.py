import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
import joblib
import os

df = pd.read_csv("data/raw_salaries.csv")

# Drop unnecessary columns
df = df.drop(columns=['Unnamed: 0', 'salary', 'salary_currency'])

# Keep only full-time employees (FT) - most relevant for job seekers
df = df[df['employment_type'] == 'FT'].drop(columns=['employment_type'])

# Remove extreme salary outliers (bottom 1% and top 1%)
q_low = df['salary_in_usd'].quantile(0.01)
q_high = df['salary_in_usd'].quantile(0.99)
df = df[(df['salary_in_usd'] >= q_low) & (df['salary_in_usd'] <= q_high)]

print(f"Shape after cleaning: {df.shape}")
print(f"Salary range after cleaning: ${df['salary_in_usd'].min():,} – ${df['salary_in_usd'].max():,}")

# Encode categorical columns
le_dict = {}
cat_cols = ['experience_level', 'job_title', 'employee_residence', 'company_location', 'company_size']

for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    le_dict[col] = le

# Save label encoders for use in backend
os.makedirs("model", exist_ok=True)
joblib.dump(le_dict, "model/label_encoders.pkl")

# Save processed data
df.to_csv("data/processed_salaries.csv", index=False)

print("\n✅ Preprocessing done!")
print(f"\nFinal columns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:\n{df.head()}")
