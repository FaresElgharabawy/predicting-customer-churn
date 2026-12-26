"""Data loading, cleaning, encoding, splitting, and normalization (Chapter 10)."""

from typing import Dict, List, Any
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_and_preprocess(
    csv_path: str = "data/WA_Fn-UseC_-Telco-Customer-Churn.csv",
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> Dict[str, Any]:
    """Load CSV, perform leak-free preprocessing, and return PyTorch tensors."""
    df = pd.read_csv(csv_path)

    # Drop identifier column if present
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Convert TotalCharges from string (may contain blank spaces) to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Separate target variable
    y_all = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(np.float32)
    X_df = df.drop(columns=["Churn"])

    # Stratified split: 70% train / 15% val / 15% test
    X_temp_df, X_test_df, y_temp, y_test = train_test_split(
        X_df, y_all, test_size=test_size, stratify=y_all, random_state=seed
    )
    relative_val_size = val_size / (1.0 - test_size)
    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_temp_df, y_temp, test_size=relative_val_size, stratify=y_temp, random_state=seed
    )

    # Fill missing TotalCharges using training median (no data leakage)
    total_charges_median = float(X_train_df["TotalCharges"].median())
    X_train_df = X_train_df.copy()
    X_val_df = X_val_df.copy()
    X_test_df = X_test_df.copy()
    for split_df in (X_train_df, X_val_df, X_test_df):
        split_df["TotalCharges"] = split_df["TotalCharges"].fillna(total_charges_median)

    # One-hot encode categorical columns and align columns to training split
    X_train_enc = pd.get_dummies(X_train_df, drop_first=True, dtype=float)
    feature_columns: List[str] = list(X_train_enc.columns)
    X_val_enc = pd.get_dummies(X_val_df, drop_first=True, dtype=float).reindex(
        columns=feature_columns, fill_value=0.0
    )
    X_test_enc = pd.get_dummies(X_test_df, drop_first=True, dtype=float).reindex(
        columns=feature_columns, fill_value=0.0
    )

    # Standardize features using training statistics only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc.values)
    X_val_scaled = scaler.transform(X_val_enc.values)
    X_test_scaled = scaler.transform(X_test_enc.values)

    # Class imbalance weight for BCEWithLogitsLoss
    num_pos = float(y_train.sum())
    num_neg = float(len(y_train) - num_pos)
    pos_weight = num_neg / max(num_pos, 1.0)

    return {
        "X_train": torch.tensor(X_train_scaled, dtype=torch.float32),
        "y_train": torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1),
        "X_val": torch.tensor(X_val_scaled, dtype=torch.float32),
        "y_val": torch.tensor(y_val.values, dtype=torch.float32).unsqueeze(1),
        "X_test": torch.tensor(X_test_scaled, dtype=torch.float32),
        "y_test": torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1),
        "input_dim": len(feature_columns),
        "feature_columns": feature_columns,
        "scaler": scaler,
        "total_charges_median": total_charges_median,
        "pos_weight": pos_weight,
    }


def preprocess_single_customer(
    customer_dict: Dict[str, Any],
    feature_columns: List[str],
    scaler_mean: List[float],
    scaler_scale: List[float],
    total_charges_median: float,
) -> torch.Tensor:
    """Convert one customer dictionary into a scaled (1, input_dim) float tensor."""
    row = dict(customer_dict)
    total_val = pd.to_numeric(row.get("TotalCharges", np.nan), errors="coerce")
    row["TotalCharges"] = total_charges_median if pd.isna(total_val) else float(total_val)

    df_one = pd.DataFrame([row])
    encoded = pd.get_dummies(df_one, dtype=float).reindex(
        columns=feature_columns, fill_value=0.0
    )

    mean = np.asarray(scaler_mean, dtype=np.float32)
    scale = np.asarray(scaler_scale, dtype=np.float32)
    x_scaled = (encoded.values.astype(np.float32) - mean) / scale
    return torch.tensor(x_scaled, dtype=torch.float32)
