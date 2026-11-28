"""Train the credit risk model and save it as ONE pipeline file.

Run from the backend/ folder:   python train_model.py
Needs: data/application_record.csv and data/credit_record.csv
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save images without opening any window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from app.features import CATEGORICAL_FEATURES, MODEL_FEATURES, engineer_features

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------- load data
app_df = pd.read_csv(DATA_DIR / "application_record.csv")
credit_df = pd.read_csv(DATA_DIR / "credit_record.csv")

# ------------------------------------------------- target (same rule as notebook)
# A customer is "high risk" if they were ever 60+ days overdue (STATUS 2,3,4,5).
credit_df["TARGET"] = credit_df["STATUS"].isin(["2", "3", "4", "5"]).astype(int)
target = credit_df.groupby("ID")["TARGET"].max().reset_index()
df = app_df.merge(target, on="ID", how="inner")
print(f"Merged dataset: {df.shape}, bad rate = {df['TARGET'].mean():.2%}")

# ------------------------------------------------- raw -> usable columns
df["AGE"] = (-df["DAYS_BIRTH"] / 365).astype(int)
# 365243 is a placeholder for "not employed" (mostly pensioners) -> 0 years
df["EMPLOYMENT_YEARS"] = np.where(df["DAYS_EMPLOYED"] > 0, 0, -df["DAYS_EMPLOYED"] / 365)

X = engineer_features(df)  # ID is deliberately NOT used
y = df["TARGET"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------- pipeline
preprocess = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES)],
    remainder="passthrough",  # numeric columns go straight through (trees don't need scaling)
)

pipeline = Pipeline(
    [
        ("prep", preprocess),
        (
            "model",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=12,
                min_samples_leaf=5,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        ),
    ]
)
pipeline.fit(X_train, y_train)

# ------------------------------------------------- evaluation
proba = pipeline.predict_proba(X_test)[:, 1]

# Risk bands from the score distribution: top 20% = Medium+, top 5% = High
medium_threshold = float(np.quantile(proba, 0.80))
high_threshold = float(np.quantile(proba, 0.95))
flagged = proba >= medium_threshold

metrics = {
    "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
    "precision_at_medium_threshold": round(float(precision_score(y_test, flagged, zero_division=0)), 4),
    "recall_at_medium_threshold": round(float(recall_score(y_test, flagged)), 4),
    "base_default_rate": round(float(y.mean()), 4),
}
print("Test metrics:", json.dumps(metrics, indent=2))

# ------------------------------------------------- figures and tables for the report
print("\nSaving report figures to the reports/ folder ...")

# 1) ROC curve
fpr, tpr, _ = roc_curve(y_test, proba)
plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr, label=f"Random Forest (AUC = {metrics['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "--", color="gray", label="Random guessing")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(REPORT_DIR / "roc_curve.png", dpi=200)
plt.close()

# 2) Precision-Recall curve
prec, rec, _ = precision_recall_curve(y_test, proba)
plt.figure(figsize=(6, 5))
plt.plot(rec, prec, label=f"Random Forest (PR-AUC = {metrics['pr_auc']:.3f})")
plt.axhline(y.mean(), linestyle="--", color="gray", label=f"Random guessing ({y.mean():.3f})")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.legend(loc="upper right")
plt.tight_layout()
plt.savefig(REPORT_DIR / "precision_recall_curve.png", dpi=200)
plt.close()

# 3) Confusion matrix at the Medium threshold (top 20% of scores flagged)
cm = confusion_matrix(y_test, flagged)
tn, fp, fn, tp = (int(v) for v in cm.ravel())
plt.figure(figsize=(5.5, 4.5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix (Medium threshold)")
plt.xticks([0, 1], ["Not flagged", "Flagged"])
plt.yticks([0, 1], ["Not high risk", "High risk"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
for (i, j), value in np.ndenumerate(cm):
    plt.text(j, i, f"{value}", ha="center", va="center",
             color="white" if value > cm.max() / 2 else "black", fontsize=13)
plt.tight_layout()
plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=200)
plt.close()
print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

# 4) Feature importance (one-hot columns are added back to their original feature)
encoded_names = pipeline.named_steps["prep"].get_feature_names_out()
raw_importance = pipeline.named_steps["model"].feature_importances_
importance = {name: 0.0 for name in MODEL_FEATURES}
for enc_name, value in zip(encoded_names, raw_importance):
    clean = enc_name.split("__", 1)[1]  # remove "cat__" / "remainder__"
    owner = next((f for f in CATEGORICAL_FEATURES if clean.startswith(f + "_")), clean)
    importance[owner] += float(value)

importance_df = (
    pd.DataFrame({"feature": list(importance), "importance": list(importance.values())})
    .sort_values("importance", ascending=False)
    .reset_index(drop=True)
)
importance_df["importance"] = importance_df["importance"].round(4)
importance_df.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

top = importance_df.head(10).iloc[::-1]
plt.figure(figsize=(8, 5))
plt.barh(top["feature"], top["importance"], color="#2f5bea")
plt.xlabel("Importance")
plt.title("Top 10 Feature Importances")
plt.tight_layout()
plt.savefig(REPORT_DIR / "feature_importance.png", dpi=200)
plt.close()

print("\nTop 10 features:")
print(importance_df.head(10).to_string(index=False))

# ------------------------------------------------- save
joblib.dump(pipeline, MODEL_DIR / "credit_risk_pipeline.joblib", compress=3)
metadata = {
    "model": "RandomForestClassifier (inside sklearn Pipeline)",
    "n_training_rows": int(len(X_train)),
    "risk_thresholds": {"medium": medium_threshold, "high": high_threshold},
    "metrics": metrics,
    "confusion_matrix_medium_threshold": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    "top_features": importance_df.head(10).to_dict(orient="records"),
}
(MODEL_DIR / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

size_mb = (MODEL_DIR / "credit_risk_pipeline.joblib").stat().st_size / 1e6
print(f"Saved models/credit_risk_pipeline.joblib ({size_mb:.1f} MB) and model_metadata.json")
print(f"Risk band limits: Medium >= {medium_threshold:.4f}, High >= {high_threshold:.4f}")
print("Report images and feature_importance.csv are in the reports/ folder.")
