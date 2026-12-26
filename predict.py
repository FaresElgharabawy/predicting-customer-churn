"""Predict customer churn using the trained pure-MLP model."""

import argparse
from typing import Dict, Any
import torch

from model import ChurnMLP
from preprocessing import preprocess_single_customer


def load_artifact(path: str = "artifacts/churn_mlp.pt"):
    """Load saved MLP weights and preprocessing parameters."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = ChurnMLP(
        input_dim=ckpt["input_dim"],
        hidden_sizes=tuple(ckpt["hidden_sizes"]),
        dropout=ckpt["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def predict_customer(model: ChurnMLP, ckpt: Dict[str, Any], customer: Dict[str, Any]) -> Dict[str, Any]:
    """Return churn probability, label, and risk level for one customer."""
    x = preprocess_single_customer(
        customer,
        feature_columns=ckpt["feature_columns"],
        scaler_mean=ckpt["scaler_mean"],
        scaler_scale=ckpt["scaler_scale"],
        total_charges_median=ckpt["total_charges_median"],
    )
    with torch.no_grad():
        prob = float(torch.sigmoid(model(x)).item())

    if prob < 0.35:
        risk = "Low"
    elif prob < 0.65:
        risk = "Medium"
    else:
        risk = "High"

    return {
        "probability": prob,
        "prediction": "Churn (Yes)" if prob >= 0.5 else "Stay (No)",
        "risk": risk,
    }


def _ask(prompt: str, default: str) -> str:
    val = input(f"{prompt} [{default}]: ").strip()
    return val if val else default


def interactive_input() -> Dict[str, Any]:
    """Collect customer information interactively from the terminal."""
    print("\nEnter customer details (press Enter to use default):")
    tenure = int(_ask("Tenure (months, 1-72)", "6"))
    monthly = float(_ask("MonthlyCharges ($)", "85.0"))
    total_default = str(round(tenure * monthly, 2))
    total = float(_ask("TotalCharges ($)", total_default))

    return {
        "gender": _ask("Gender (Male/Female)", "Female"),
        "SeniorCitizen": int(_ask("SeniorCitizen (0/1)", "0")),
        "Partner": _ask("Partner (Yes/No)", "No"),
        "Dependents": _ask("Dependents (Yes/No)", "No"),
        "tenure": tenure,
        "PhoneService": _ask("PhoneService (Yes/No)", "Yes"),
        "MultipleLines": _ask("MultipleLines (Yes/No/No phone service)", "No"),
        "InternetService": _ask("InternetService (DSL/Fiber optic/No)", "Fiber optic"),
        "OnlineSecurity": _ask("OnlineSecurity (Yes/No/No internet service)", "No"),
        "OnlineBackup": _ask("OnlineBackup (Yes/No/No internet service)", "No"),
        "DeviceProtection": _ask("DeviceProtection (Yes/No/No internet service)", "No"),
        "TechSupport": _ask("TechSupport (Yes/No/No internet service)", "No"),
        "StreamingTV": _ask("StreamingTV (Yes/No/No internet service)", "Yes"),
        "StreamingMovies": _ask("StreamingMovies (Yes/No/No internet service)", "Yes"),
        "Contract": _ask("Contract (Month-to-month/One year/Two year)", "Month-to-month"),
        "PaperlessBilling": _ask("PaperlessBilling (Yes/No)", "Yes"),
        "PaymentMethod": _ask(
            "PaymentMethod (Electronic check/Mailed check/Bank transfer (automatic)/Credit card (automatic))",
            "Electronic check",
        ),
        "MonthlyCharges": monthly,
        "TotalCharges": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict churn with the trained MLP model.")
    parser.add_argument("--demo", action="store_true", help="Run predictions on 2 sample customers.")
    parser.add_argument("--model", default="artifacts/churn_mlp.pt", help="Path to saved model artifact.")
    args = parser.parse_args()

    model, ckpt = load_artifact(args.model)

    if args.demo:
        samples = [
            (
                "Sample 1: High-Risk New Customer",
                {
                    "gender": "Female",
                    "SeniorCitizen": 1,
                    "Partner": "No",
                    "Dependents": "No",
                    "tenure": 3,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": "Fiber optic",
                    "OnlineSecurity": "No",
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": "No",
                    "StreamingTV": "Yes",
                    "StreamingMovies": "Yes",
                    "Contract": "Month-to-month",
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": "Electronic check",
                    "MonthlyCharges": 95.0,
                    "TotalCharges": 285.0,
                },
            ),
            (
                "Sample 2: Loyal Long-Term Customer",
                {
                    "gender": "Male",
                    "SeniorCitizen": 0,
                    "Partner": "Yes",
                    "Dependents": "Yes",
                    "tenure": 60,
                    "PhoneService": "Yes",
                    "MultipleLines": "Yes",
                    "InternetService": "DSL",
                    "OnlineSecurity": "Yes",
                    "OnlineBackup": "Yes",
                    "DeviceProtection": "Yes",
                    "TechSupport": "Yes",
                    "StreamingTV": "No",
                    "StreamingMovies": "No",
                    "Contract": "Two year",
                    "PaperlessBilling": "No",
                    "PaymentMethod": "Bank transfer (automatic)",
                    "MonthlyCharges": 55.0,
                    "TotalCharges": 3300.0,
                },
            ),
        ]
        print("\n=== Customer Churn MLP Demo Predictions ===")
        for label, customer in samples:
            res = predict_customer(model, ckpt, customer)
            print(f"\n{label}")
            print(f"  Contract: {customer['Contract']} | Tenure: {customer['tenure']} mo | Monthly: ${customer['MonthlyCharges']}")
            print(f"  Churn Probability : {res['probability'] * 100:.1f}%")
            print(f"  Prediction        : {res['prediction']}")
            print(f"  Risk Level        : {res['risk']}")
    else:
        customer = interactive_input()
        res = predict_customer(model, ckpt, customer)
        print("\n=== Prediction Result ===")
        print(f"  Churn Probability : {res['probability'] * 100:.1f}%")
        print(f"  Prediction        : {res['prediction']}")
        print(f"  Risk Level        : {res['risk']}")


if __name__ == "__main__":
    main()
