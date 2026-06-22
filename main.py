import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score
)

from xgboost import XGBClassifier

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Dataset Shape:", df.shape)

# =====================================
# DATA CLEANING
# =====================================

df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["TotalCharges"] = df["TotalCharges"].fillna(
    df["TotalCharges"].median()
)

# Target Encoding
df["Churn"] = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# One-Hot Encoding
df = pd.get_dummies(df, drop_first=True)

# =====================================
# SPLIT DATA
# =====================================

X = df.drop("Churn", axis=1)
y = df["Churn"]
feature_columns = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =====================================
# FEATURE SCALING
# =====================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =====================================
# LOGISTIC REGRESSION
# =====================================

print("\n========== Logistic Regression ==========")

lr_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_scaled, y_train)

lr_pred = lr_model.predict(X_test_scaled)

lr_prob = lr_model.predict_proba(X_test_scaled)[:, 1]

lr_acc = accuracy_score(y_test, lr_pred)
lr_auc = roc_auc_score(y_test, lr_prob)

print("Accuracy:", round(lr_acc, 4))
print("ROC AUC :", round(lr_auc, 4))
print(classification_report(y_test, lr_pred))

# =====================================
# RANDOM FOREST
# =====================================

print("\n========== Random Forest ==========")

rf_model = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_acc = accuracy_score(y_test, rf_pred)
rf_auc = roc_auc_score(y_test, rf_prob)

print("Accuracy:", round(rf_acc, 4))
print("ROC AUC :", round(rf_auc, 4))
print(classification_report(y_test, rf_pred))

# =====================================
# XGBOOST
# =====================================

print("\n========== XGBoost ==========")

xgb_model = XGBClassifier(
    n_estimators=500,
    learning_rate=0.03,
    max_depth=4,
    min_child_weight=3,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric="logloss"
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_prob = xgb_model.predict_proba(X_test)[:, 1]

xgb_acc = accuracy_score(y_test, xgb_pred)
xgb_auc = roc_auc_score(y_test, xgb_prob)

print("Accuracy:", round(xgb_acc, 4))
print("ROC AUC :", round(xgb_auc, 4))
print(classification_report(y_test, xgb_pred))

from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, xgb_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("XGBoost Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()

# =====================================
# MODEL COMPARISON
# =====================================

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Accuracy": [
        lr_acc,
        rf_acc,
        xgb_acc
    ],
    "ROC_AUC": [
        lr_auc,
        rf_auc,
        xgb_auc
    ]
})

print("\n========== MODEL COMPARISON ==========")
print(results.sort_values(
    by="ROC_AUC",
    ascending=False
))

# =====================================
# BEST MODEL SELECTION
# =====================================

best_model = xgb_model
best_name = "XGBoost"

print(f"\nBest Model: {best_name}")

# =====================================
# FEATURE IMPORTANCE (XGBOOST)
# =====================================

if best_name == "XGBoost":

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": xgb_model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTop 15 Features")
    print(importance.head(15))

# =====================================
# SAVE MODEL
# =====================================
joblib.dump(
    best_model,
    "best_churn_model.pkl"
)

joblib.dump(
    scaler,
    "scaler.pkl"
)

joblib.dump(
    feature_columns,
    "feature_columns.pkl"
)
# =====================================
# SAVE MODEL
# =====================================
import os

# Create models folder if it doesn't exist
os.makedirs("models", exist_ok=True)

# Save files inside models folder
joblib.dump(best_model, "models/best_churn_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(feature_columns, "models/feature_columns.pkl")

print("\nModel Saved Successfully")
print("Saved File: models/best_churn_model.pkl")
print("Saved File: models/scaler.pkl")
print("Saved File: models/feature_columns.pkl")