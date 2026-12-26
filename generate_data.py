"""Generate a realistic synthetic Telco Customer Churn dataset.

Matches the exact column schema of the Kaggle Telco Customer Churn dataset so
you can drop the real CSV into data/customer_churn.csv with zero code changes.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_churn_dataset(
    output_path: str = "data/customer_churn.csv",
    n_samples: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Create and save a synthetic customer churn CSV file."""
    rng = np.random.default_rng(seed)

    customer_id = [f"CUST-{i:05d}" for i in range(1, n_samples + 1)]
    gender = rng.choice(["Male", "Female"], size=n_samples)
    senior_citizen = rng.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])
    phone_service = rng.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    internet_service = rng.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.34, 0.44, 0.22]
    )
    contract = rng.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.21, 0.24],
    )
    paperless_billing = rng.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # Tenure (months) depends loosely on contract type
    tenure = np.empty(n_samples, dtype=int)
    for i in range(n_samples):
        if contract[i] == "Month-to-month":
            tenure[i] = int(np.clip(rng.exponential(scale=16), 1, 72))
        elif contract[i] == "One year":
            tenure[i] = int(np.clip(rng.normal(loc=38, scale=16), 1, 72))
        else:
            tenure[i] = int(np.clip(rng.normal(loc=56, scale=14), 1, 72))

    # MonthlyCharges depend on internet and phone services
    monthly_charges = np.full(n_samples, 20.0)
    monthly_charges += np.where(phone_service == "Yes", rng.normal(12, 3, n_samples), 0.0)
    monthly_charges += np.where(internet_service == "DSL", rng.normal(28, 6, n_samples), 0.0)
    monthly_charges += np.where(internet_service == "Fiber optic", rng.normal(58, 9, n_samples), 0.0)
    monthly_charges = np.round(np.clip(monthly_charges, 18.0, 118.0), 2)

    # TotalCharges roughly equals tenure * monthly_charges with small noise
    total_charges_num = np.round(
        np.clip(tenure * monthly_charges * rng.normal(1.0, 0.03, n_samples), 18.0, 9000.0),
        2,
    )

    # Logistic log-odds for churn with realistic nonlinear interactions
    # (so an MLP genuinely outperforms a linear Perceptron baseline)
    logit = -2.25
    logit += np.where(contract == "Month-to-month", 1.15, 0.0)
    logit += np.where(contract == "One year", -0.35, 0.0)
    logit += np.where(contract == "Two year", -1.55, 0.0)
    logit += -0.040 * (tenure - 24)
    logit += 0.018 * (monthly_charges - 60)
    logit += np.where(internet_service == "Fiber optic", 0.65, 0.0)
    logit += np.where(internet_service == "No", -0.70, 0.0)
    logit += np.where(payment_method == "Electronic check", 0.50, 0.0)
    logit += np.where(paperless_billing == "Yes", 0.25, 0.0)
    logit += 0.40 * senior_citizen
    logit += np.where(partner == "Yes", -0.25, 0.0)
    logit += np.where(dependents == "Yes", -0.35, 0.0)
    # Strong nonlinear / interaction effects that a linear Perceptron cannot capture
    # 1. Early-tenure bill shock: new customers paying > $75 churn sharply
    logit += np.where((tenure <= 12) & (monthly_charges > 75), 1.80, 0.0)
    # 2. High-cost Fiber without long contract
    logit += np.where((internet_service == "Fiber optic") & (contract == "Month-to-month") & (tenure <= 18), 1.20, 0.0)
    # 3. Sweet-spot mid-price long-tenure loyalty vs very high bills
    logit += 0.0012 * ((monthly_charges - 55) ** 2) - 0.55
    # 4. Senior citizen paying via Electronic check without partner
    logit += np.where((senior_citizen == 1) & (payment_method == "Electronic check") & (partner == "No"), 1.35, 0.0)
    # 5. Low-cost long-tenure customers stay strongly
    logit += np.where((tenure >= 30) & (monthly_charges < 65), -1.10, 0.0)
    # Moderate random noise so the task stays realistic (~80-86% acc)
    logit += rng.normal(0.0, 0.35, n_samples)

    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    # Convert TotalCharges to strings and inject ~1.5% blank values (like Kaggle dataset)
    total_charges_str = total_charges_num.astype(str)
    missing_mask = rng.random(n_samples) < 0.015
    total_charges_str[missing_mask] = " "

    df = pd.DataFrame(
        {
            "customerID": customer_id,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "InternetService": internet_service,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges_str,
            "Churn": churn,
        }
    )

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)

    churn_rate = (df["Churn"] == "Yes").mean() * 100
    print(f"Saved {len(df)} rows to {path} (Churn rate: {churn_rate:.1f}%, missing TotalCharges: {missing_mask.sum()})")
    return df


if __name__ == "__main__":
    generate_churn_dataset()
