import sqlite3
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ---------- 1. Load data from SQL ----------
conn = sqlite3.connect("data/fraud.db")
df = pd.read_sql("SELECT * FROM transactions", conn)
conn.close()

X = df.drop("Class", axis=1)
y = df["Class"]

# ---------- 2. Stratified split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ---------- 3. Scaling (fit on train only) ----------
scaler = RobustScaler()
cols_to_scale = ["Time", "Amount"]
X_train = X_train.copy()
X_test = X_test.copy()
X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

print("Before SMOTE:", np.bincount(y_train))

# ---------- 4. SMOTE (train only) ----------
smote = SMOTE(sampling_strategy=0.5, random_state=42)  # fraud = 50% of normal
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
print("After SMOTE:", np.bincount(y_train_res))

# ---------- 5. XGBoost ----------
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train_res, y_train_res)

# ---------- 6. Evaluation ----------
y_proba = model.predict_proba(X_test)[:, 1]
y_pred = (y_proba >= 0.5).astype(int)

print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall   :", round(recall_score(y_test, y_pred), 4))
print("F1-score :", round(f1_score(y_test, y_pred), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 4))
print("PR-AUC   :", round(average_precision_score(y_test, y_proba), 4))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Fraud"],
    yticklabels=["Normal", "Fraud"],
)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# Precision-Recall curve
prec, rec, _ = precision_recall_curve(y_test, y_proba)
plt.figure(figsize=(6, 4))
plt.plot(rec, prec)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.savefig("outputs/pr_curve.png", dpi=150, bbox_inches="tight")
plt.close()

# Feature importance
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(7, 8))
imp.tail(15).plot(kind="barh")
plt.title("Top 15 Feature Importances")
plt.savefig("outputs/feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------- 7. Save artifacts ----------
joblib.dump(model, "models/xgb_model.joblib")
joblib.dump(scaler, "models/scaler.joblib")
joblib.dump(list(X.columns), "models/feature_columns.joblib")
print("\nModel saved to models/")

