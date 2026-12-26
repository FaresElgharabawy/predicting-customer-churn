"""Train, compare, evaluate, and save pure-MLP Customer Churn models."""

import copy
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

from generate_data import generate_churn_dataset
from model import ChurnMLP, Perceptron, count_parameters
from preprocessing import load_and_preprocess


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict_probs(model: nn.Module, X: torch.Tensor) -> Tuple[np.ndarray, float]:
    """Return predicted churn probabilities and inference time (ms/sample)."""
    model.eval()
    start = time.perf_counter()
    with torch.no_grad():
        logits = model(X)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return probs, elapsed_ms / max(len(X), 1)


def evaluate_probs(probs: np.ndarray, y_true: np.ndarray, threshold: float = 0.5) -> Dict:
    """Compute binary classification metrics from predicted probabilities."""
    preds = (probs >= threshold).astype(int)
    y_int = y_true.astype(int)
    return {
        "accuracy": float(accuracy_score(y_int, preds)),
        "precision": float(precision_score(y_int, preds, zero_division=0)),
        "recall": float(recall_score(y_int, preds, zero_division=0)),
        "f1": float(f1_score(y_int, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_int, probs)),
        "cm": confusion_matrix(y_int, preds),
    }


def train_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    optimizer_name: str = "adam",
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 50,
    batch_size: int = 64,
    pos_weight: Optional[float] = None,
    patience: int = 8,
) -> Tuple[nn.Module, Dict[str, List[float]], float]:
    """Train a PyTorch model with BCEWithLogitsLoss and Early Stopping."""
    dataset = TensorDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    pw_tensor = torch.tensor([pos_weight], dtype=torch.float32) if pos_weight is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)

    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "momentum":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    start_time = time.perf_counter()
    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(xb)
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == yb).sum().item()
            total += len(xb)

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_preds = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = (val_preds == y_val).float().mean().item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    train_time = time.perf_counter() - start_time
    model.load_state_dict(best_state)
    return model, history, train_time


def save_plots(
    adam_history: Dict[str, List[float]],
    ensemble_probs: np.ndarray,
    y_test_np: np.ndarray,
    ensemble_cm: np.ndarray,
    results: List[Dict],
    output_dir: Path,
) -> None:
    """Save training curves, confusion matrix + ROC, and model comparison charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Training curves (main Adam MLP)
    epochs_range = range(1, len(adam_history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs_range, adam_history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs_range, adam_history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("Adam MLP - Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted BCE Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, adam_history["train_acc"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs_range, adam_history["val_acc"], label="Val Acc", linewidth=2)
    axes[1].set_title("Adam MLP - Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    # 2. Confusion Matrix + ROC Curve (MLP Ensemble)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    im = axes[0].imshow(ensemble_cm, cmap="Blues")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["Stay (0)", "Churn (1)"])
    axes[0].set_yticklabels(["Stay (0)", "Churn (1)"])
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title("MLP Ensemble - Confusion Matrix")
    thresh = ensemble_cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if ensemble_cm[i, j] > thresh else "black"
            axes[0].text(j, i, str(ensemble_cm[i, j]), ha="center", va="center", color=color, fontsize=13)

    fpr, tpr, _ = roc_curve(y_test_np, ensemble_probs)
    auc_val = roc_auc_score(y_test_np, ensemble_probs)
    axes[1].plot(fpr, tpr, label=f"MLP Ensemble (AUC = {auc_val:.3f})", linewidth=2)
    axes[1].plot([0, 1], [0, 1], "--", color="gray", label="Random")
    axes[1].set_title("ROC Curve")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_roc.png", dpi=150)
    plt.close(fig)

    # 3. Model comparison bar chart (F1-Score & ROC-AUC)
    names = [r["name"] for r in results]
    f1_scores = [r["f1"] for r in results]
    auc_scores = [r["roc_auc"] for r in results]
    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    b1 = ax.bar(x - width / 2, f1_scores, width, label="F1-Score")
    b2 = ax.bar(x + width / 2, auc_scores, width, label="ROC-AUC")
    ax.set_ylabel("Score")
    ax.set_title("Pure MLP Experiments Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")

    plt.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)


def main() -> None:
    data_path = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    if not data_path.exists():
        data_path = Path("data/customer_churn.csv")
        if not data_path.exists():
            print("Dataset not found. Generating synthetic Telco Customer Churn data...")
            generate_churn_dataset(str(data_path))

    print(f"Using dataset: {data_path}")
    data = load_and_preprocess(str(data_path), seed=42)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]
    y_test_np = y_test.squeeze(1).numpy()
    input_dim = data["input_dim"]
    pos_weight = data["pos_weight"]
    hidden_sizes = (64, 32)
    dropout = 0.2

    print(
        f"\nData loaded: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}, "
        f"Features={input_dim}, pos_weight={pos_weight:.2f}\n"
    )

    results: List[Dict] = []

    def record(name: str, probs: np.ndarray, params: int, train_s: float, inf_ms: float) -> Dict:
        m = evaluate_probs(probs, y_test_np)
        row = {
            "name": name,
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "roc_auc": m["roc_auc"],
            "params": params,
            "train_s": train_s,
            "inf_ms": inf_ms,
            "cm": m["cm"],
        }
        results.append(row)
        return row

    # 1. Perceptron Baseline (Chapter 2)
    set_seed(42)
    p_model, _, p_time = train_model(
        Perceptron(input_dim), X_train, y_train, X_val, y_val,
        optimizer_name="adam", lr=1e-2, weight_decay=0.0, epochs=50, pos_weight=pos_weight,
    )
    p_probs, p_inf = predict_probs(p_model, X_test)
    record("Perceptron Baseline", p_probs, count_parameters(p_model), p_time, p_inf)

    # 2. MLP with SGD (Chapter 6)
    set_seed(42)
    sgd_model, _, sgd_time = train_model(
        ChurnMLP(input_dim, hidden_sizes, dropout), X_train, y_train, X_val, y_val,
        optimizer_name="sgd", lr=0.05, weight_decay=0.0, epochs=50, pos_weight=pos_weight,
    )
    sgd_probs, sgd_inf = predict_probs(sgd_model, X_test)
    record("MLP (SGD)", sgd_probs, count_parameters(sgd_model), sgd_time, sgd_inf)

    # 3. MLP with SGD + Momentum (Chapter 8)
    set_seed(42)
    mom_model, _, mom_time = train_model(
        ChurnMLP(input_dim, hidden_sizes, dropout), X_train, y_train, X_val, y_val,
        optimizer_name="momentum", lr=0.01, weight_decay=1e-4, epochs=50, pos_weight=pos_weight,
    )
    mom_probs, mom_inf = predict_probs(mom_model, X_test)
    record("MLP (SGD+Momentum)", mom_probs, count_parameters(mom_model), mom_time, mom_inf)

    # 4. MLP with Adam + Regularization + Early Stopping (Chapters 8 & 9)
    set_seed(42)
    adam_model, adam_history, adam_time = train_model(
        ChurnMLP(input_dim, hidden_sizes, dropout), X_train, y_train, X_val, y_val,
        optimizer_name="adam", lr=1e-3, weight_decay=1e-4, epochs=50, pos_weight=pos_weight,
    )
    adam_probs, adam_inf = predict_probs(adam_model, X_test)
    record("MLP (Adam+Reg)", adam_probs, count_parameters(adam_model), adam_time, adam_inf)

    # 5. Ensemble of 3 Pure MLPs (Chapter 15)
    seeds = [42, 100, 2026]
    ens_probs_list = []
    ens_train_time = 0.0
    ens_inf_time = 0.0
    ens_params = 0
    for s in seeds:
        set_seed(s)
        m, _, t_s = train_model(
            ChurnMLP(input_dim, hidden_sizes, dropout), X_train, y_train, X_val, y_val,
            optimizer_name="adam", lr=1e-3, weight_decay=1e-4, epochs=50, pos_weight=pos_weight,
        )
        pr, inf_ms = predict_probs(m, X_test)
        ens_probs_list.append(pr)
        ens_train_time += t_s
        ens_inf_time += inf_ms
        ens_params += count_parameters(m)

    ensemble_probs = np.mean(ens_probs_list, axis=0)
    ens_row = record("MLP Ensemble (x3)", ensemble_probs, ens_params, ens_train_time, ens_inf_time)

    # Print formatted comparison table
    header = (
        f"{'Model':<22} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | "
        f"{'AUC':>6} | {'Params':>7} | {'Train(s)':>8} | {'Inf(ms/s)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in results:
        print(
            f"{r['name']:<22} | {r['accuracy']:>6.3f} | {r['precision']:>6.3f} | "
            f"{r['recall']:>6.3f} | {r['f1']:>6.3f} | {r['roc_auc']:>6.3f} | "
            f"{r['params']:>7d} | {r['train_s']:>8.2f} | {r['inf_ms']:>9.5f}"
        )

    # Save best single MLP artifact using plain primitives/state_dict
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifacts_dir / "churn_mlp.pt"
    torch.save(
        {
            "state_dict": adam_model.state_dict(),
            "input_dim": int(input_dim),
            "hidden_sizes": list(hidden_sizes),
            "dropout": float(dropout),
            "feature_columns": list(data["feature_columns"]),
            "scaler_mean": data["scaler"].mean_.tolist(),
            "scaler_scale": data["scaler"].scale_.tolist(),
            "total_charges_median": float(data["total_charges_median"]),
        },
        artifact_path,
    )
    print(f"\nSaved trained MLP model artifact to: {artifact_path}")

    # Save evaluation plots
    results_dir = Path("results")
    save_plots(adam_history, ensemble_probs, y_test_np, ens_row["cm"], results, results_dir)
    print(f"Saved evaluation plots to: {results_dir}/")


if __name__ == "__main__":
    main()
