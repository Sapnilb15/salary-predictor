import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
import joblib

df = pd.read_csv("data/processed_salaries.csv")

X = df.drop("salary_in_usd", axis=1)
y = df["salary_in_usd"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")

# Compare 3 models
models = {
    "Ridge Regression": Ridge(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    results[name] = {"RMSE": rmse, "R2": r2}
    print(f"\n{name}:")
    print(f"  RMSE: ${rmse:,.0f}")
    print(f"  R² Score: {r2:.3f}")

# Save best model (XGBoost)
best_model = models["XGBoost"]
joblib.dump(best_model, "model/salary_model.pkl")
joblib.dump(list(X.columns), "model/feature_names.pkl")

print("\n✅ XGBoost model saved!")
print(f"\nFeatures used: {list(X.columns)}")
