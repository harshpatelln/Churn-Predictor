"""Minimal reproduction of the SHAP crash in app.py 'Predict one customer' page.

Mirrors app.py:483-484 exactly:
    explainer = shap.TreeExplainer(churn_model, data[REQUIRED], feature_perturbation="interventional")
    shap_values = explainer.shap_values(data[REQUIRED])

Expected (pre-fix): raises InvalidModelError because churn_model is a sklearn Pipeline.
Expected (post-fix): prints SHAP OK and a non-empty impact table.
"""
import joblib
import shap
import pandas as pd
import numpy as np

REQUIRED = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

m = joblib.load("churn_model.joblib")
data = pd.read_csv("segmented_customers.csv", encoding="utf-8")

# --- new (fixed) code path, mirroring app.py ---
background = shap.sample(data[REQUIRED], min(100, len(data[REQUIRED])))
explainer = shap.Explainer(m.predict_proba, background)
explanation = explainer(data[REQUIRED])
shap_values = explanation.values if hasattr(explanation, "values") else explanation

if isinstance(shap_values, list):
    shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
shap_row = shap_values[0]

imp_df = pd.DataFrame({
    "Feature": REQUIRED,
    "Impact": np.abs(shap_row)
}).sort_values("Impact", ascending=False)

print("SHAP OK")
print(imp_df.head(5).to_string(index=False))
