"""AIE231 Neural Networks (2026) — Complete 8-Part Pure-MLP Experimental Suite.

Dataset: Kaggle Telco Customer Churn (data/WA_Fn-UseC_-Telco-Customer-Churn.csv)
Outputs:
  - results/experiment_summary.json
  - results/exp4_class_imbalance_cm.png
  - results/exp5_activations.png
  - results/exp7_training_behaviour.png
  - results/exp8_cpu_gpu_benchmark.png
"""

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

SEED = 42
DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
RESULTS_DIR = Path("results")
QUANT_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Part 1: Custom Dataset & Leak-Free Data Pipeline
# ---------------------------------------------------------------------------
class ChurnDataset(Dataset):
    """Custom PyTorch Dataset for Telco Customer Churn."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def build_data_pipeline(
    csv_path: Path = DATA_PATH,
    seed: int = SEED,
) -> Dict:
    """Standardize ONLY the 3 quantitative features using training stats; leave binaries raw."""
    df = pd.read_csv(csv_path)
    total_rows = len(df)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    missing_total_charges = int(df["TotalCharges"].isna().sum())

    y = (df["Churn"].astype(str).str.strip().str.lower() == "yes").astype(np.int64).values
    X_df = df.drop(columns=["Churn"]).copy()

    # Stratified 70 / 15 / 15 split with fixed seed
    X_temp_df, X_test_df, y_temp, y_test = train_test_split(
        X_df, y, test_size=0.15, stratify=y, random_state=seed
    )
    X_train_df, X_val_df, y_train, y_val = train_test_split(
        X_temp_df, y_temp, test_size=0.15 / 0.85, stratify=y_temp, random_state=seed
    )

    # Impute missing TotalCharges using training median only
    train_median = float(X_train_df["TotalCharges"].median())
    X_train_df = X_train_df.copy()
    X_val_df = X_val_df.copy()
    X_test_df = X_test_df.copy()
    for split_df in (X_train_df, X_val_df, X_test_df):
        split_df["TotalCharges"] = split_df["TotalCharges"].fillna(train_median)

    # One-hot encode categorical variables (keep binary columns as 0/1)
    X_train_enc = pd.get_dummies(X_train_df, drop_first=True, dtype=np.float32)
    feature_cols = list(X_train_enc.columns)
    X_val_enc = pd.get_dummies(X_val_df, drop_first=True, dtype=np.float32).reindex(
        columns=feature_cols, fill_value=0.0
    )
    X_test_enc = pd.get_dummies(X_test_df, drop_first=True, dtype=np.float32).reindex(
        columns=feature_cols, fill_value=0.0
    )

    # Standardize ONLY the quantitative columns using training-set mean and std
    scaler = StandardScaler()
    X_train_enc[QUANT_COLS] = scaler.fit_transform(X_train_enc[QUANT_COLS])
    X_val_enc[QUANT_COLS] = scaler.transform(X_val_enc[QUANT_COLS])
    X_test_enc[QUANT_COLS] = scaler.transform(X_test_enc[QUANT_COLS])

    X_train = X_train_enc.values.astype(np.float32)
    X_val = X_val_enc.values.astype(np.float32)
    X_test = X_test_enc.values.astype(np.float32)

    quant_stats = {
        col: {"mean": round(float(m), 4), "std": round(float(s), 4)}
        for col, m, s in zip(QUANT_COLS, scaler.mean_, scaler.scale_)
    }

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "input_dim": int(X_train.shape[1]),
        "num_quant_features": len(QUANT_COLS),
        "num_binary_features": int(X_train.shape[1] - len(QUANT_COLS)),
        "feature_cols": feature_cols,
        "train_median_total_charges": round(train_median, 2),
        "missing_total_charges": missing_total_charges,
        "total_rows": int(total_rows),
        "quant_stats": quant_stats,
        "class_counts": {
            "total": {"stay_0": int((y == 0).sum()), "churn_1": int((y == 1).sum())},
            "train": {"stay_0": int((y_train == 0).sum()), "churn_1": int((y_train == 1).sum())},
            "val": {"stay_0": int((y_val == 0).sum()), "churn_1": int((y_val == 1).sum())},
            "test": {"stay_0": int((y_test == 0).sum()), "churn_1": int((y_test == 1).sum())},
        },
        "train_ds": ChurnDataset(X_train, y_train),
        "val_ds": ChurnDataset(X_val, y_val),
        "test_ds": ChurnDataset(X_test, y_test),
    }


# ---------------------------------------------------------------------------
# Model Definitions (Pure Feed-Forward / Softmax Baseline)
# ---------------------------------------------------------------------------
class SoftmaxBaseline(nn.Module):
    """Single linear layer returning 2 raw logits for nn.CrossEntropyLoss."""

    def __init__(self, input_dim: int, num_classes: int = 2):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def make_activation(name: str) -> nn.Module:
    mapping = {
        "Sigmoid": nn.Sigmoid,
        "Tanh": nn.Tanh,
        "ReLU": nn.ReLU,
        "LeakyReLU": lambda: nn.LeakyReLU(0.01),
        "ELU": nn.ELU,
        "SiLU": nn.SiLU,
    }
    return mapping[name]()


class FlexibleMLP(nn.Module):
    """Pure Feed-Forward MLP returning raw class logits."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Tuple[int, ...] = (128, 64, 32),
        num_classes: int = 2,
        activation: str = "ReLU",
        use_batchnorm: bool = False,
        dropout: float = 0.0,
        init_mode: str = "xavier",
    ):
        super().__init__()
        layers: List[nn.Module] = []
        self.linear_layers: List[nn.Linear] = []
        in_dim = input_dim

        for h in hidden_sizes:
            lin = nn.Linear(in_dim, h)
            layers.append(lin)
            self.linear_layers.append(lin)
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h

        out_lin = nn.Linear(in_dim, num_classes)
        layers.append(out_lin)
        self.linear_layers.append(out_lin)
        self.net = nn.Sequential(*layers)
        self._init_weights(init_mode, activation)

    def _init_weights(self, init_mode: str, activation: str) -> None:
        for lin in self.linear_layers[:-1]:
            if init_mode == "he" and activation in ("ReLU", "LeakyReLU"):
                nn.init.kaiming_normal_(lin.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(lin.weight)
            nn.init.zeros_(lin.bias)
        nn.init.xavier_uniform_(self.linear_layers[-1].weight)
        nn.init.zeros_(self.linear_layers[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def evaluate_classifier(
    model: nn.Module,
    X_np: np.ndarray,
    y_np: np.ndarray,
    criterion: Optional[nn.Module] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    """Evaluate model strictly under model.eval() and torch.no_grad()."""
    model.eval()
    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_np, dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(X_t)
        loss = float(criterion(logits, y_t).item()) if criterion is not None else None
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = logits.argmax(dim=1).cpu().numpy()

    cm = confusion_matrix(y_np, preds)
    tn, fp, fn, tp = cm.ravel()
    acc_0 = float(tn / max(tn + fp, 1))
    acc_1 = float(tp / max(tp + fn, 1))

    return {
        "loss": round(loss, 4) if loss is not None else None,
        "accuracy": round(float(accuracy_score(y_np, preds)), 4),
        "class_0_acc": round(acc_0, 4),
        "class_1_acc": round(acc_1, 4),
        "precision": round(float(precision_score(y_np, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_np, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_np, preds, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_np, preds, average="macro", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_np, probs)), 4),
        "cm": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def train_ce_model(
    model: nn.Module,
    data: Dict,
    epochs: int = 30,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    class_weights: Optional[torch.Tensor] = None,
    patience: Optional[int] = None,
    track_grads: bool = False,
    seed: int = SEED,
) -> Dict:
    """Reusable CrossEntropy training loop with optional gradient tracking & early stopping."""
    set_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    drop_last = (len(data["train_ds"]) % batch_size) == 1
    loader = DataLoader(data["train_ds"], batch_size=batch_size, shuffle=True, generator=gen, drop_last=drop_last)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    layer_grad_norms: Dict[str, List[float]] = {}
    if track_grads and hasattr(model, "linear_layers"):
        for idx in range(len(model.linear_layers)):
            key = f"layer_{idx + 1}" if idx < len(model.linear_layers) - 1 else "output"
            layer_grad_norms[key] = []

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    updates_per_epoch = len(loader)

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        grad_accum = {k: 0.0 for k in layer_grad_norms}
        n_batches = 0

        for xb, yb in loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()

            if track_grads and layer_grad_norms:
                for idx, lin in enumerate(model.linear_layers):
                    key = f"layer_{idx + 1}" if idx < len(model.linear_layers) - 1 else "output"
                    grad_accum[key] += float(lin.weight.grad.norm(2).item())
                n_batches += 1

            optimizer.step()
            running_loss += float(loss.item()) * len(xb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(xb)

        tr_loss = running_loss / total
        tr_acc = correct / total
        val_metrics = evaluate_classifier(model, data["X_val"], data["y_val"], criterion)

        train_losses.append(tr_loss)
        val_losses.append(val_metrics["loss"])
        train_accs.append(tr_acc)
        val_accs.append(val_metrics["accuracy"])

        if track_grads and layer_grad_norms:
            for k in layer_grad_norms:
                layer_grad_norms[k].append(grad_accum[k] / max(n_batches, 1))

        if val_metrics["loss"] < best_val_loss - 1e-4:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if patience is not None and no_improve >= patience:
                break

    elapsed = time.perf_counter() - t0
    if patience is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate_classifier(model, data["X_test"], data["y_test"], criterion)
    return {
        "train_losses": [round(x, 4) for x in train_losses],
        "val_losses": [round(x, 4) for x in val_losses],
        "train_accs": [round(x, 4) for x in train_accs],
        "val_accs": [round(x, 4) for x in val_accs],
        "layer_grad_norms": {k: [round(x, 5) for x in v] for k, v in layer_grad_norms.items()},
        "best_epoch": best_epoch,
        "stopped_epoch": len(train_losses),
        "updates_per_epoch": updates_per_epoch,
        "train_time_s": round(elapsed, 3),
        "avg_epoch_s": round(elapsed / max(len(train_losses), 1), 4),
        "params": count_params(model),
        "test": test_metrics,
    }


def compute_dead_relu_fraction(model: FlexibleMLP, X_np: np.ndarray) -> float:
    """Estimate fraction of hidden neurons outputting exactly zero across the test set."""
    model.eval()
    X_t = torch.tensor(X_np, dtype=torch.float32)
    dead_total = 0
    neurons_total = 0
    x = X_t
    with torch.no_grad():
        for module in model.net:
            x = module(x)
            if isinstance(module, nn.ReLU):
                dead_mask = (x == 0).all(dim=0)
                dead_total += int(dead_mask.sum().item())
                neurons_total += int(x.shape[1])
    return round(dead_total / max(neurons_total, 1), 4)


# ---------------------------------------------------------------------------
# Part 6: Exact Backpropagation by Hand + PyTorch Autograd Verification
# ---------------------------------------------------------------------------
def run_hand_backprop() -> Dict:
    """2 -> 2 -> 2 network with ReLU hidden layer & Softmax Cross-Entropy loss."""
    x = np.array([1.0, -2.0], dtype=np.float64)
    y_idx = 1
    W1 = np.array([[0.5, -0.5], [-0.2, 0.4]], dtype=np.float64)
    b1 = np.array([0.1, -0.1], dtype=np.float64)
    W2 = np.array([[0.3, -0.6], [-0.4, 0.8]], dtype=np.float64)
    b2 = np.array([0.0, 0.2], dtype=np.float64)

    # Forward pass (analytical / NumPy)
    z1 = W1 @ x + b1
    a1 = np.maximum(0.0, z1)
    z2 = W2 @ a1 + b2
    z2_shifted = z2 - np.max(z2)
    exp_z2 = np.exp(z2_shifted)
    probs = exp_z2 / np.sum(exp_z2)
    loss = float(-np.log(probs[y_idx]))

    # Backward pass (analytical / NumPy)
    y_onehot = np.zeros(2, dtype=np.float64)
    y_onehot[y_idx] = 1.0
    dz2 = probs - y_onehot
    dW2 = np.outer(dz2, a1)
    db2 = dz2.copy()
    da1 = W2.T @ dz2
    relu_grad = (z1 > 0.0).astype(np.float64)
    dz1 = da1 * relu_grad
    dW1 = np.outer(dz1, x)
    db1 = dz1.copy()

    # PyTorch autograd verification (float64 for tight numerical match)
    xt = torch.tensor(x, dtype=torch.float64)
    yt = torch.tensor([y_idx], dtype=torch.long)
    W1t = torch.tensor(W1, dtype=torch.float64, requires_grad=True)
    b1t = torch.tensor(b1, dtype=torch.float64, requires_grad=True)
    W2t = torch.tensor(W2, dtype=torch.float64, requires_grad=True)
    b2t = torch.tensor(b2, dtype=torch.float64, requires_grad=True)

    z1t = W1t @ xt + b1t
    a1t = torch.relu(z1t)
    z2t = W2t @ a1t + b2t
    losst = nn.CrossEntropyLoss()(z2t.unsqueeze(0), yt)
    losst.backward()

    diffs = {
        "loss": float(abs(loss - float(losst.item()))),
        "dW2": float(np.max(np.abs(dW2 - W2t.grad.numpy()))),
        "db2": float(np.max(np.abs(db2 - b2t.grad.numpy()))),
        "dW1": float(np.max(np.abs(dW1 - W1t.grad.numpy()))),
        "db1": float(np.max(np.abs(db1 - b1t.grad.numpy()))),
    }
    max_diff = max(diffs.values())
    assert max_diff < 1e-6, f"Autograd mismatch: {diffs}"

    def rlist(arr):
        return np.round(arr, 6).tolist()

    return {
        "inputs": {"x": rlist(x), "y": y_idx, "W1": rlist(W1), "b1": rlist(b1), "W2": rlist(W2), "b2": rlist(b2)},
        "forward": {"z1": rlist(z1), "a1": rlist(a1), "z2": rlist(z2), "probs": rlist(probs), "loss": round(loss, 6)},
        "backward_manual": {
            "dz2": rlist(dz2), "dW2": rlist(dW2), "db2": rlist(db2),
            "da1": rlist(da1), "relu_grad": rlist(relu_grad), "dz1": rlist(dz1),
            "dW1": rlist(dW1), "db1": rlist(db1),
        },
        "backward_autograd": {
            "loss": round(float(losst.item()), 6),
            "dW2": rlist(W2t.grad.numpy()),
            "db2": rlist(b2t.grad.numpy()),
            "dW1": rlist(W1t.grad.numpy()),
            "db1": rlist(b1t.grad.numpy()),
        },
        "max_abs_diffs": {k: float(f"{v:.2e}") for k, v in diffs.items()},
        "overall_max_diff": float(f"{max_diff:.2e}"),
        "verified": bool(max_diff < 1e-6),
    }


# ---------------------------------------------------------------------------
# Plotting Helpers (Clean White Academic Style for Report / PDF)
# ---------------------------------------------------------------------------
def plot_exp4_confusion_matrices(plain_res: Dict, weighted_res: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    items = [
        ("Plain Cross-Entropy\n" f"(Acc={plain_res['accuracy']:.3f}, Churn Rec={plain_res['recall']:.3f})", np.array(plain_res["cm"])),
        ("Class-Weighted Cross-Entropy\n" f"(Acc={weighted_res['accuracy']:.3f}, Churn Rec={weighted_res['recall']:.3f})", np.array(weighted_res["cm"])),
    ]
    for ax, (title, cm) in zip(axes, items):
        im = ax.imshow(cm, cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Stay (0)", "Churn (1)"])
        ax.set_yticklabels(["Stay (0)", "Churn (1)"])
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title, fontsize=11, fontweight="bold")
        thresh = cm.max() / 2.0
        for i in range(2):
            for j in range(2):
                row_pct = cm[i, j] / max(cm[i].sum(), 1) * 100
                color = "white" if cm[i, j] > thresh else "black"
                ax.text(j, i, f"{cm[i, j]}\n({row_pct:.1f}%)", ha="center", va="center", color=color, fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_exp5_activations(act_results: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    colors = ["#ef4444", "#f59e0b", "#2563eb", "#0ea5e9", "#10b981", "#8b5cf6"]

    for (name, res), color in zip(act_results.items(), colors):
        epochs = range(1, len(res["train_losses"]) + 1)
        axes[0].plot(epochs, res["train_losses"], label=f"{name} (AUC={res['test']['roc_auc']:.3f})", color=color, linewidth=2)
    axes[0].set_title("Training Loss Curves by Activation (3×64 MLP)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    layer_keys = ["layer_1", "layer_2", "layer_3", "output"]
    layer_labels = ["Layer 1", "Layer 2", "Layer 3", "Output"]
    x = np.arange(len(layer_keys))
    width = 0.13
    for i, ((name, res), color) in enumerate(zip(act_results.items(), colors)):
        mean_norms = [float(np.mean(res["layer_grad_norms"][k])) for k in layer_keys]
        offset = (i - 2.5) * width
        axes[1].bar(x + offset, mean_norms, width, label=name, color=color)

    axes[1].set_title("Mean Weight Gradient L2 Norm per Layer", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Network Layer")
    axes[1].set_ylabel("Mean ||∂L/∂W||₂")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(layer_labels)
    axes[1].set_yscale("log")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_exp7_training_behaviour(lr_res: Dict, bs_res: Dict, es_res: Dict, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.5))

    # Panel 1: LR sweep
    for lr_str, res in lr_res.items():
        ep = range(1, len(res["val_losses"]) + 1)
        axes[0].plot(ep, res["val_losses"], label=f"lr={lr_str} (Acc={res['test']['accuracy']:.3f})", linewidth=2)
    axes[0].set_title("Learning Rate Sweep (Val Loss)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation Cross-Entropy Loss")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.3)

    # Panel 2: Batch size vs epoch time & updates
    bs_labels = list(bs_res.keys())
    epoch_times = [bs_res[k]["avg_epoch_s"] for k in bs_labels]
    updates = [bs_res[k]["updates_per_epoch"] for k in bs_labels]
    ax2 = axes[1]
    bars = ax2.bar(bs_labels, epoch_times, color="#2563eb", alpha=0.88, width=0.55)
    ax2.set_title("Batch Size: Time/Epoch & Updates", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Avg Time per Epoch (s)", color="#2563eb")
    ax2.grid(axis="y", alpha=0.3)
    for bar, upd in zip(bars, updates):
        ax2.annotate(f"{upd} upd/ep", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                     ha="center", va="bottom", fontsize=8, xytext=(0, 3), textcoords="offset points")

    # Panel 3: Train vs Val curve with Early Stopping marker
    ep_es = range(1, len(es_res["train_losses"]) + 1)
    axes[2].plot(ep_es, es_res["train_losses"], label="Train Loss", linewidth=2, color="#2563eb")
    axes[2].plot(ep_es, es_res["val_losses"], label="Val Loss", linewidth=2, color="#ef4444")
    axes[2].axvline(es_res["best_epoch"], color="#10b981", linestyle="--", linewidth=1.8,
                    label=f"Best Epoch ({es_res['best_epoch']})")
    axes[2].set_title(f"Early Stopping (stopped @ ep {es_res['stopped_epoch']})", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Cross-Entropy Loss")
    axes[2].legend(fontsize=8.5)
    axes[2].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)


def plot_exp8_benchmark(bench_res: Dict, out_path: Path) -> None:
    batch_sizes = bench_res["batch_sizes"]
    widths = bench_res["widths"]
    configs = [f"B={b}\nW={w}" for b in batch_sizes for w in widths]
    t_multi = [row["cpu_multi_s"] for row in bench_res["rows"]]
    t_single = [row["cpu_single_s"] for row in bench_res["rows"]]

    x = np.arange(len(configs))
    has_gpu = bench_res["cuda_available"]
    width = 0.27 if has_gpu else 0.36

    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    if has_gpu:
        t_gpu = [row["gpu_s"] for row in bench_res["rows"]]
        ax.bar(x - width, t_single, width, label="CPU (1 thread)", color="#64748b")
        ax.bar(x, t_multi, width, label=f"CPU ({bench_res['cpu_threads']} threads)", color="#2563eb")
        ax.bar(x + width, t_gpu, width, label="CUDA GPU", color="#10b981")
        ax.set_title("Epoch Training Time: CPU vs CUDA GPU", fontsize=11, fontweight="bold")
    else:
        ax.bar(x - width / 2, t_single, width, label="CPU (1 thread)", color="#64748b")
        ax.bar(x + width / 2, t_multi, width, label=f"CPU ({bench_res['cpu_threads']} threads)", color="#2563eb")
        ax.set_title("Epoch Training Time: CPU Single-Thread vs Multi-Thread (CUDA Unavailable)", fontsize=11, fontweight="bold")

    ax.set_xlabel("Configuration (Batch Size B, 3-Layer Width W)")
    ax.set_ylabel("Avg Time per Epoch (s)")
    ax.set_xticks(x)
    ax.set_xticklabels(configs, fontsize=8.5)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Part 8: CPU vs GPU Benchmark
# ---------------------------------------------------------------------------
def benchmark_device(
    X_np: np.ndarray,
    y_np: np.ndarray,
    batch_size: int,
    width: int,
    device: torch.device,
    timed_epochs: int = 5,
) -> float:
    set_seed(SEED)
    model = FlexibleMLP(X_np.shape[1], (width, width, width), num_classes=2, activation="ReLU").to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    X_t = torch.tensor(X_np, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_np, dtype=torch.long, device=device)
    n = len(y_t)

    def run_one_epoch() -> None:
        model.train()
        for start in range(0, n, batch_size):
            xb = X_t[start:start + batch_size]
            yb = y_t[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

    # Warmup epoch
    run_one_epoch()
    t0 = time.perf_counter()
    for _ in range(timed_epochs):
        run_one_epoch()
    return round((time.perf_counter() - t0) / timed_epochs, 5)


def run_part8_benchmark(data: Dict) -> Dict:
    batch_sizes = [32, 128, 512]
    widths = [32, 128, 512]
    default_threads = torch.get_num_threads()
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU Only (No CUDA GPU)"

    rows = []
    for b in batch_sizes:
        for w in widths:
            torch.set_num_threads(default_threads)
            t_multi = benchmark_device(data["X_train"], data["y_train"], b, w, torch.device("cpu"))

            torch.set_num_threads(1)
            t_single = benchmark_device(data["X_train"], data["y_train"], b, w, torch.device("cpu"))

            t_gpu = None
            if cuda_available:
                t_gpu = benchmark_device(data["X_train"], data["y_train"], b, w, torch.device("cuda"))

            torch.set_num_threads(default_threads)
            rows.append({
                "batch_size": b,
                "width": w,
                "params": count_params(FlexibleMLP(data["input_dim"], (w, w, w))),
                "cpu_single_s": t_single,
                "cpu_multi_s": t_multi,
                "gpu_s": t_gpu,
                "mt_speedup": round(t_single / max(t_multi, 1e-6), 2),
            })

    return {
        "cuda_available": cuda_available,
        "gpu_name": device_name,
        "cpu_threads": default_threads,
        "batch_sizes": batch_sizes,
        "widths": widths,
        "rows": rows,
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: Dict = {}

    print("=== Part 1: Data Pipeline ===")
    data = build_data_pipeline()
    summary["part1_data"] = {
        "dataset_file": str(DATA_PATH),
        "total_rows": data["total_rows"],
        "input_dim": data["input_dim"],
        "num_quant_features": data["num_quant_features"],
        "num_binary_features": data["num_binary_features"],
        "missing_total_charges": data["missing_total_charges"],
        "train_median_total_charges": data["train_median_total_charges"],
        "quant_stats": data["quant_stats"],
        "class_counts": data["class_counts"],
    }
    print(f"Rows={data['total_rows']} | Features={data['input_dim']} ({data['num_quant_features']} quant scaled, {data['num_binary_features']} binary) | Missing TotalCharges={data['missing_total_charges']}")

    print("\n=== Part 2: Softmax Baseline ===")
    p2_model = SoftmaxBaseline(data["input_dim"], num_classes=2)
    p2_res = train_ce_model(p2_model, data, epochs=40, batch_size=64, lr=1e-2, weight_decay=0.0)
    summary["part2_softmax_baseline"] = p2_res
    print(f"Softmax Baseline: Acc={p2_res['test']['accuracy']:.4f}, C0={p2_res['test']['class_0_acc']:.4f}, C1={p2_res['test']['class_1_acc']:.4f}, MacroF1={p2_res['test']['macro_f1']:.4f}, AUC={p2_res['test']['roc_auc']:.4f}, Params={p2_res['params']}")

    print("\n=== Part 3: Pure MLP (3 Hidden Layers: 128-64-32) ===")
    p3_model = FlexibleMLP(data["input_dim"], (128, 64, 32), activation="ReLU", use_batchnorm=True, dropout=0.25, init_mode="he")
    p3_res = train_ce_model(p3_model, data, epochs=40, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=8)
    summary["part3_mlp"] = p3_res
    print(f"MLP (128-64-32):  Acc={p3_res['test']['accuracy']:.4f}, C0={p3_res['test']['class_0_acc']:.4f}, C1={p3_res['test']['class_1_acc']:.4f}, F1={p3_res['test']['f1']:.4f}, AUC={p3_res['test']['roc_auc']:.4f}, Params={p3_res['params']}")

    print("\n=== Part 4: Class Imbalance (Plain vs Class-Weighted Cross-Entropy) ===")
    n0 = data["class_counts"]["train"]["stay_0"]
    n1 = data["class_counts"]["train"]["churn_1"]
    n_tot = n0 + n1
    w0 = n_tot / (2.0 * n0)
    w1 = n_tot / (2.0 * n1)
    weights = torch.tensor([w0, w1], dtype=torch.float32)

    p4_plain_model = FlexibleMLP(data["input_dim"], (128, 64, 32), activation="ReLU", use_batchnorm=True, dropout=0.25, init_mode="he")
    p4_plain = train_ce_model(p4_plain_model, data, epochs=35, batch_size=64, lr=1e-3, weight_decay=1e-4, class_weights=None)
    p4_weighted_model = FlexibleMLP(data["input_dim"], (128, 64, 32), activation="ReLU", use_batchnorm=True, dropout=0.25, init_mode="he")
    p4_weighted = train_ce_model(p4_weighted_model, data, epochs=35, batch_size=64, lr=1e-3, weight_decay=1e-4, class_weights=weights)

    summary["part4_class_imbalance"] = {
        "weights": {"stay_0": round(w0, 4), "churn_1": round(w1, 4)},
        "plain": p4_plain,
        "weighted": p4_weighted,
    }
    plot_exp4_confusion_matrices(p4_plain["test"], p4_weighted["test"], RESULTS_DIR / "exp4_class_imbalance_cm.png")
    print(f"Plain CE:    Acc={p4_plain['test']['accuracy']:.4f}, Rec(Churn)={p4_plain['test']['recall']:.4f}, F1={p4_plain['test']['f1']:.4f}, AUC={p4_plain['test']['roc_auc']:.4f}")
    print(f"Weighted CE: Acc={p4_weighted['test']['accuracy']:.4f}, Rec(Churn)={p4_weighted['test']['recall']:.4f}, F1={p4_weighted['test']['f1']:.4f}, AUC={p4_weighted['test']['roc_auc']:.4f} (weights=[{w0:.3f}, {w1:.3f}])")

    print("\n=== Part 5: Activation Function Study (3x64 MLP, No BatchNorm) ===")
    activations = ["Sigmoid", "Tanh", "ReLU", "LeakyReLU", "ELU", "SiLU"]
    act_results = {}
    for act in activations:
        set_seed(SEED)
        m = FlexibleMLP(data["input_dim"], (64, 64, 64), activation=act, use_batchnorm=False, dropout=0.0, init_mode="xavier")
        r = train_ce_model(m, data, epochs=25, batch_size=64, lr=1e-3, weight_decay=0.0, track_grads=True, seed=SEED)
        r["dead_relu_fraction"] = compute_dead_relu_fraction(m, data["X_test"]) if act == "ReLU" else None
        r["mean_layer_grad_norms"] = {
            k: round(float(np.mean(v)), 5) for k, v in r["layer_grad_norms"].items()
        }
        act_results[act] = r
        print(f"  {act:<10} Acc={r['test']['accuracy']:.4f}, F1={r['test']['f1']:.4f}, AUC={r['test']['roc_auc']:.4f}, L1_grad={r['mean_layer_grad_norms']['layer_1']:.5f}, Out_grad={r['mean_layer_grad_norms']['output']:.5f}")

    summary["part5_activations"] = act_results
    plot_exp5_activations(act_results, RESULTS_DIR / "exp5_activations.png")

    print("\n=== Part 6: Backpropagation by Hand + Autograd Verification ===")
    p6 = run_hand_backprop()
    summary["part6_hand_backprop"] = p6
    print(f"  Loss={p6['forward']['loss']} | Verified={p6['verified']} | Max Abs Diff={p6['overall_max_diff']:.2e}")

    print("\n=== Part 7: Training Behaviour (LR Sweep, Batch Size, Early Stopping) ===")
    lr_results = {}
    for lr in (1e-4, 1e-3, 1e-2, 1e-1):
        m = FlexibleMLP(data["input_dim"], (128, 64, 32), activation="ReLU", use_batchnorm=True, dropout=0.25, init_mode="he")
        r = train_ce_model(m, data, epochs=25, batch_size=64, lr=lr, weight_decay=1e-4, seed=SEED)
        lr_results[f"{lr:g}"] = r
        print(f"  LR={lr:<7g} Acc={r['test']['accuracy']:.4f}, AUC={r['test']['roc_auc']:.4f}, FinalValLoss={r['val_losses'][-1]:.4f}")

    bs_results = {}
    for bs in (16, 64, 256, 1024):
        m = FlexibleMLP(data["input_dim"], (128, 64, 32), activation="ReLU", use_batchnorm=True, dropout=0.25, init_mode="he")
        r = train_ce_model(m, data, epochs=15, batch_size=bs, lr=1e-3, weight_decay=1e-4, seed=SEED)
        bs_results[str(bs)] = r
        print(f"  BS={bs:<5d} Upd/Ep={r['updates_per_epoch']:<4d} AvgEp={r['avg_epoch_s']:.4f}s Acc={r['test']['accuracy']:.4f} AUC={r['test']['roc_auc']:.4f}")

    es_model = FlexibleMLP(data["input_dim"], (128, 64, 32), activation="ReLU", use_batchnorm=True, dropout=0.25, init_mode="he")
    es_res = train_ce_model(es_model, data, epochs=60, batch_size=64, lr=1e-3, weight_decay=1e-4, patience=7, seed=SEED)
    print(f"  EarlyStop: BestEpoch={es_res['best_epoch']}, StoppedEpoch={es_res['stopped_epoch']}, TestAcc={es_res['test']['accuracy']:.4f}, AUC={es_res['test']['roc_auc']:.4f}")

    summary["part7_training_behaviour"] = {
        "lr_sweep": lr_results,
        "batch_size_sweep": bs_results,
        "early_stopping": es_res,
    }
    plot_exp7_training_behaviour(lr_results, bs_results, es_res, RESULTS_DIR / "exp7_training_behaviour.png")

    print("\n=== Part 8: CPU vs GPU Benchmark ===")
    p8 = run_part8_benchmark(data)
    summary["part8_cpu_gpu"] = p8
    plot_exp8_benchmark(p8, RESULTS_DIR / "exp8_cpu_gpu_benchmark.png")
    print(f"  CUDA={p8['cuda_available']} | Device={p8['gpu_name']} | CPU Threads={p8['cpu_threads']}")
    for row in p8["rows"]:
        print(f"  B={row['batch_size']:<3d} W={row['width']:<3d} Params={row['params']:<7d} 1T={row['cpu_single_s']:.4f}s {p8['cpu_threads']}T={row['cpu_multi_s']:.4f}s Speedup={row['mt_speedup']}x")

    out_json = RESULTS_DIR / "experiment_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved complete summary to: {out_json}")


if __name__ == "__main__":
    main()
