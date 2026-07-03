"""Predict churn probability for a single customer."""
from __future__ import annotations
import os, joblib
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def predict(record: dict) -> dict:
    model = joblib.load(os.path.join(HERE, "models", "model.pkl"))
    proba = float(model.predict_proba(pd.DataFrame([record]))[0, 1])
    return {"will_churn": bool(proba >= 0.5), "churn_probability": round(proba, 4)}


if __name__ == "__main__":
    sample = {
        "gender": "Female", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 191.0,
    }
    print(predict(sample))
