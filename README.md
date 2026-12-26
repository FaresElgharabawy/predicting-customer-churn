# Customer Churn Prediction (Pure MLP)

مشروع عملي وبسيط لمادة **Neural Networks** يعتمد بالكامل على **MLP فقط** (Multilayer Perceptron) باستخدام **PyTorch** لتوقع احتمالية ترك عميل لشركة اتصالات (Customer Churn Prediction).

---

## هيكل المشروع (Project Structure)

```text
Neural Network Project/
├── generate_data.py       # توليد بيانات عملاء مشابهة لـ Kaggle Telco Churn
├── preprocessing.py       # تنظيف البيانات، One-Hot Encoding، Scaling، وتقسيم Train/Val/Test
├── model.py               # نماذج MLP صافية (Perceptron Baseline + ChurnMLP)
├── train.py               # التدريب، المقارنة بين 5 تجارب، حفظ الموديل والرسومات
├── predict.py             # تجربة التوقع على عميل جديد (--demo أو تفاعلي)
├── app.py                 # تطبيق ويب عملي (FastAPI) للتوقع الفردي والـ Batch CSV
├── run.bat                # ملف تشغيل سريع بضغطة واحدة (يفتح المتصفح تلقائيًا)
├── static/
│   └── index.html         # واجهة الداشبورد (تحليل عميل، رفع CSV، نتائج الـ MLP)
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # بيانات Kaggle الحقيقية (7,043 عميل)
├── artifacts/
│   └── churn_mlp.pt       # الموديل المدرب وإعدادات الـ Preprocessing
└── results/
    ├── training_curves.png
    ├── confusion_matrix_roc.png
    └── model_comparison.png
```

---

## ربط المشروع بالمنهج (Syllabus Mapping)

| الملف / الجزء | الشابتر في المنهج |
|---|---|
| `Perceptron` في `model.py` | Ch 2: The Perceptron |
| `ChurnMLP` (Linear + BatchNorm + ReLU + Dropout) | Ch 5 & 14: MLP & Sequential Models |
| `BCEWithLogitsLoss(pos_weight=...)` | Ch 6: Loss Functions & Imbalanced Data |
| `loss.backward()` و `optimizer.step()` | Ch 7: Backpropagation |
| مقارنة `SGD` vs `SGD + Momentum` vs `Adam` | Ch 8: Advanced Optimization |
| `Dropout` + `L2 (weight_decay)` + `Early Stopping` | Ch 9: Regularization Techniques |
| Median imputation + One-Hot + `StandardScaler` + He/Xavier Init | Ch 10: Data Prep, Init & Normalization |
| Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix | Ch 12: Model Evaluation |
| Params count + Train time + Inference ms/sample | Ch 13: Efficiency Considerations |
| Ensemble من 3 شبكات MLP بـ seeds مختلفة | Ch 15: Ensemble Modeling |
| بيانات جدولية (Tabular Data) حقيقية | Ch 16: Structured Data Applications |

---

## طريقة التشغيل (How to Run)

استخدم Python 3.12 (المثبت عليه PyTorch والمكتبات المطلوبة):

```powershell
# 1. تدريب الموديلات ومقارنة النتائج وحفظ الرسومات
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" train.py

# 2. تجربة التوقع السريعة على عميلين (واحد خطورته عالية وواحد مستمر)
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" predict.py --demo

# 3. إدخال بيانات عميل بنفسك من التيرمينال
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" predict.py

# 4. تشغيل تطبيق الويب (Dashboard) وفتحه على http://127.0.0.1:8000
# يمكنك الضغط مرتين على run.bat أو تشغيل الأمر التالي:
& "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" app.py
```

---

## البيانات المستخدمة (Dataset)

المشروع شغال مباشرة على الداتا الحقيقية **Kaggle Telco Customer Churn** الموجودة في:
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv` (`7,043` عميل، مع معالجة القيم المفقودة في `TotalCharges` وتحويل الأعمدة الفئوية باستخدام One-Hot Encoding).
المصدر: https://www.kaggle.com/datasets/blastchar/telco-customer-churn

*(لو الملف مش موجود، `train.py` بيولّد تلقائيًا نسخة بديلة من خلال `generate_data.py`.)*
