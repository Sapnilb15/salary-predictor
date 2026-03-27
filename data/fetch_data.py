import pandas as pd

df = pd.read_csv("data/ds_salaries.csv")
df.to_csv("data/raw_salaries.csv", index=False)

print("✅ Data loaded!")
print(f"Shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nSalary range: ${df['salary_in_usd'].min():,} – ${df['salary_in_usd'].max():,}")
print(f"\nExperience levels: {df['experience_level'].unique()}")
print(f"\nJob titles sample: {df['job_title'].unique()[:10]}")
