import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, f1_score, classification_report

# 1. Load data
df = pd.read_csv("data/ecommerce_sessions.csv")

# 2. Quick class balance & duplicate check
print("=== CLASS BALANCE (Converted) ===")
print(df["Converted"].value_counts())
print(df["Converted"].value_counts(normalize=True).round(4) * 100)
print("\nDuplicate rows:", df.duplicated().sum())

# 3. Feature Engineering
df["Total_Pages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]
df["Total_Duration"] = (
    df["Administrative_Duration"]
    + df["Informational_Duration"]
    + df["ProductRelated_Duration"]
)
df["Avg_Time_Per_Product_Page"] = df["ProductRelated_Duration"] / (
    df["ProductRelated"] + 1
)

# 4. Define features and target
target = "Converted"
X = df.drop(columns=[target])
y = df[target]

# Convert Weekend bool to int so encoders handle it cleanly
X["Weekend"] = X["Weekend"].astype(int)

categorical_cols = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]
numeric_cols = [col for col in X.columns if col not in categorical_cols]

# 5. Train / Test split (stratified to keep the same purchase % in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            categorical_cols,
        ),
    ]
)

# 7. Train Baseline: Logistic Regression
lr_pipe = Pipeline(
    [
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]
)
lr_pipe.fit(X_train, y_train)
lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
lr_preds = lr_pipe.predict(X_test)

print("\n=== LOGISTIC REGRESSION (BASELINE) ===")
print(f"ROC-AUC: {roc_auc_score(y_test, lr_probs):.4f}")
print(f"F1-Score: {f1_score(y_test, lr_preds):.4f}")
print(classification_report(y_test, lr_preds))

# 8. Train Advanced Model: HistGradientBoosting
hgb_pipe = Pipeline(
    [
        ("prep", preprocessor),
        (
            "model",
            HistGradientBoostingClassifier(
                random_state=42, class_weight="balanced", max_depth=6
            ),
        ),
    ]
)
hgb_pipe.fit(X_train, y_train)
hgb_probs = hgb_pipe.predict_proba(X_test)[:, 1]
hgb_preds = hgb_pipe.predict(X_test)

print("\n=== HIST GRADIENT BOOSTING ===")
print(f"ROC-AUC: {roc_auc_score(y_test, hgb_probs):.4f}")
print(f"F1-Score: {f1_score(y_test, hgb_preds):.4f}")
print(classification_report(y_test, hgb_preds))

# 9. Save the best model & column info
joblib.dump(hgb_pipe, "models/purchase_intent_model.joblib")
print("\nSaved model to models/purchase_intent_model.joblib")