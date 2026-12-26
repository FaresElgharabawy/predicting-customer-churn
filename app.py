"""FastAPI web application for Customer Churn Prediction & Retention (Pure MLP)."""

import io
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from predict import load_artifact, predict_customer

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_PATH = BASE_DIR / "artifacts" / "churn_mlp.pt"
RESULTS_DIR = BASE_DIR / "results"
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="Customer Retention AI (Pure MLP)", version="1.0.0")

# Load trained MLP model and preprocessing parameters once at startup
model, ckpt = load_artifact(str(ARTIFACT_PATH))

if RESULTS_DIR.exists():
    app.mount("/results", StaticFiles(directory=str(RESULTS_DIR)), name="results")


class CustomerInput(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "No"
    Dependents: str = "No"
    tenure: int = 3
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 95.0
    TotalCharges: float = 285.0


class BatchCSVInput(BaseModel):
    csv_text: str


def build_recommendations(customer: Dict[str, Any], prob: float) -> List[str]:
    """Generate practical retention actions tailored to the customer's profile."""
    recs: List[str] = []
    if customer.get("Contract") == "Month-to-month":
        recs.append("Offer a discounted 1-year or 2-year contract upgrade to lock in retention.")
    if customer.get("tenure", 0) <= 12:
        recs.append("Schedule a proactive onboarding check-in — new customers under 12 months are highest risk.")
    if customer.get("OnlineSecurity") == "No" and customer.get("InternetService") != "No":
        recs.append("Bundle complimentary Online Security for 3 months to increase service stickiness.")
    if customer.get("TechSupport") == "No" and customer.get("InternetService") != "No":
        recs.append("Provide priority Tech Support access to prevent service frustration.")
    if customer.get("PaymentMethod") == "Electronic check":
        recs.append("Incentivize switching from Electronic Check to automatic Bank Transfer or Credit Card.")
    if customer.get("MonthlyCharges", 0) >= 80:
        recs.append("Review monthly billing and offer a loyalty discount or right-sized plan.")

    if prob < 0.35:
        recs.append("Customer is stable — maintain service quality and enroll in loyalty perks.")
    elif not recs:
        recs.append("Reach out to gather service feedback and offer a personalized retention incentive.")

    return recs


def risk_level_from_prob(prob: float) -> str:
    if prob < 0.35:
        return "Low"
    if prob < 0.65:
        return "Medium"
    return "High"


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": "ChurnMLP",
        "input_dim": ckpt["input_dim"],
        "hidden_sizes": ckpt["hidden_sizes"],
    }


@app.post("/api/predict")
def predict_single(payload: CustomerInput):
    customer = payload.model_dump()
    result = predict_customer(model, ckpt, customer)
    prob = result["probability"]
    return {
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100.0, 1),
        "prediction": result["prediction"],
        "risk": result["risk"],
        "recommendations": build_recommendations(customer, prob),
    }


@app.post("/api/predict-batch")
def predict_batch(payload: BatchCSVInput):
    if not payload.csv_text.strip():
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    try:
        df_raw = pd.read_csv(io.StringIO(payload.csv_text))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}")

    if len(df_raw) == 0:
        raise HTTPException(status_code=400, detail="CSV contains no customer rows.")

    df = df_raw.copy()
    customer_ids = (
        df["customerID"].astype(str)
        if "customerID" in df.columns
        else pd.Series([f"ROW-{i + 1}" for i in range(len(df))])
    )

    drop_cols = [c for c in ("customerID", "Churn") if c in df.columns]
    X_df = df.drop(columns=drop_cols).copy()

    if "TotalCharges" in X_df.columns:
        X_df["TotalCharges"] = pd.to_numeric(X_df["TotalCharges"], errors="coerce").fillna(
            ckpt["total_charges_median"]
        )

    # One-hot encode and align to exact training feature columns
    X_enc = pd.get_dummies(X_df, dtype=float).reindex(
        columns=ckpt["feature_columns"], fill_value=0.0
    )

    mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
    scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    X_scaled = (X_enc.values.astype(np.float32) - mean) / scale
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    with torch.no_grad():
        probs = torch.sigmoid(model(X_tensor)).squeeze(1).cpu().numpy()

    risks = [risk_level_from_prob(float(p)) for p in probs]
    prob_pcts = np.round(probs * 100.0, 1)

    high_count = sum(1 for r in risks if r == "High")
    med_count = sum(1 for r in risks if r == "Medium")
    low_count = sum(1 for r in risks if r == "Low")

    monthly_col = (
        pd.to_numeric(df["MonthlyCharges"], errors="coerce").fillna(0.0).values
        if "MonthlyCharges" in df.columns
        else np.zeros(len(df))
    )
    revenue_at_risk = float(monthly_col[probs >= 0.5].sum())

    # Build scored report for download
    report_df = df_raw.copy()
    report_df["ChurnProbabilityPct"] = prob_pcts
    report_df["RiskLevel"] = risks
    report_csv = report_df.to_csv(index=False)

    # Build top 15 highest-risk customers table
    summary_df = pd.DataFrame(
        {
            "customerID": customer_ids.values,
            "Contract": df["Contract"].astype(str).values if "Contract" in df.columns else "-",
            "tenure": pd.to_numeric(df["tenure"], errors="coerce").fillna(0).astype(int).values
            if "tenure" in df.columns
            else 0,
            "MonthlyCharges": np.round(monthly_col, 2),
            "churn_prob_pct": prob_pcts,
            "risk": risks,
        }
    )
    top_df = summary_df.sort_values("churn_prob_pct", ascending=False).head(15)

    return {
        "total_customers": int(len(df)),
        "high_risk_count": int(high_count),
        "medium_risk_count": int(med_count),
        "low_risk_count": int(low_count),
        "avg_churn_prob_pct": round(float(prob_pcts.mean()), 1),
        "monthly_revenue_at_risk": round(revenue_at_risk, 2),
        "top_risk_customers": top_df.to_dict(orient="records"),
        "report_csv": report_csv,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
