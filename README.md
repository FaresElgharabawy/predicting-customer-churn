# Customer Churn Prediction (Pure MLP)

This is a practical, simple project for the **Neural Networks** course. It uses only an **MLP** (Multilayer Perceptron) with **PyTorch** to predict the likelihood of a customer leaving a telecommunications company (customer churn prediction).

---

## Project Structure

```text
Neural Network Project/
├── generate_data.py       # Generate customer data similar to the Kaggle Telco Churn dataset
├── preprocessing.py       # Clean data, apply One-Hot Encoding and Scaling, and split into train/validation/test sets
├── model.py               # Pure MLP models (Perceptron Baseline + ChurnMLP)
├── train.py               # Train, compare 5 experiments, and save the model and plots
├── predict.py             # Try predictions on a new customer (--demo or interactive)
├── app.py                 # Practical web app (FastAPI) for individual predictions and batch CSV
├── run.bat                # One-click launcher (opens the browser automatically)
├── static/
│   └── index.html         # Dashboard interface (customer analysis, CSV upload, and MLP results)
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Kaggle Telco Customer Churn dataset (7,043 customer records)
├── artifacts/
│   └── churn_mlp.pt       # Trained model and preprocessing settings
└── results/
    ├── training_curves.png
    ├── confusion_matrix_roc.png
    └── model_comparison.png
```

---

## Project Syllabus Mapping

| File / Component | Syllabus Chapter |
|---|---|
| `Perceptron` in `model.py` | Ch 2: The Perceptron |
| `ChurnMLP` (Linear + BatchNorm + ReLU + Dropout) | Ch 5 & 14: MLP & Sequential Models |
| `BCEWithLogitsLoss(pos_weight=...)` | Ch 6: Loss Functions & Imbalanced Data |
| `loss.backward()` and `optimizer.step()` | Ch 7: Backpropagation |
| Compare `SGD` vs `SGD + Momentum` vs `Adam` | Ch 8: Advanced Optimization |
| `Dropout` + `L2 (weight_decay)` + `Early Stopping` | Ch 9: Regularization Techniques |
| Median imputation + One-Hot + `StandardScaler` + He/Xavier Init | Ch 10: Data Prep, Init & Normalization |
| Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix | Ch 12: Model Evaluation |
| Params count + Train time + Inference ms/sample | Ch 13: Efficiency Considerations |
| Ensemble of 3 MLP networks with different seeds | Ch 15: Ensemble Modeling |
| Real tabular data (Tabular Data) | Ch 16: Structured Data Applications |

---

## How to Run

Use Python 3.12 (with PyTorch and the required libraries installed):

```powershell
# 1. Train the models, compare the results, and save the plots
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" train.py

# 2. Quickly try predictions for two customers (one high-risk and one who stays)
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" predict.py --demo

# 3. Enter your own customer data in the terminal
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" predict.py

# 4. Run the web app (dashboard) and open it at http://127.0.0.1:8000
# You can double-click run.bat or run the following command:
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" app.py
```

---

## Dataset

The project uses the original **Kaggle Telco Customer Churn** dataset directly:
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7,043` customers, with missing values in `TotalCharges` handled and categorical columns converted using One-Hot Encoding).
Source: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

If the CSV is missing, `train.py` stops with a clear error instead of generating synthetic data. You can still run `generate_data.py` manually to create a synthetic dataset.
