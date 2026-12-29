from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

# 1. Setup paths (portable, relative to project root)
BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# 2. Load data and recreate the exact engineered features
df = pd.read_csv(BASE_DIR / "data" / "ecommerce_sessions.csv")
df["Total_Pages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]
df["Total_Duration"] = (
    df["Administrative_Duration"]
    + df["Informational_Duration"]
    + df["ProductRelated_Duration"]
)
df["Avg_Time_Per_Product_Page"] = df["ProductRelated_Duration"] / (
    df["ProductRelated"] + 1
)

X = df.drop(columns=["Converted"]).copy()
X["Weekend"] = X["Weekend"].astype(int)

# 3. Load saved pipeline and split into preprocessor + model
pipe = joblib.load(BASE_DIR / "models" / "purchase_intent_model.joblib")
preprocessor = pipe.named_steps["prep"]
model = pipe.named_steps["model"]

# Transform a 500-row sample so SHAP runs fast on CPU
X_sample = X.sample(n=500, random_state=42)
X_transformed = preprocessor.transform(X_sample)
feature_names = [
    name.replace("num__", "").replace("cat__", "")
    for name in preprocessor.get_feature_names_out()
]
X_transformed_df = pd.DataFrame(X_transformed, columns=feature_names)

# 4. Run SHAP TreeExplainer
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_transformed_df)

# 5. Save Global Feature Importance (Summary Beeswarm Plot)
plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_transformed_df, max_display=15, show=False)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "shap_summary_beeswarm.png", dpi=150)
plt.close()

# 6. Save Global Bar Plot (Mean |SHAP|)
plt.figure(figsize=(10, 6))
shap.plots.bar(shap_values, max_display=15, show=False)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "shap_feature_importance_bar.png", dpi=150)
plt.close()

# 7. Save Local Explanation for the highest-intent session in the sample
probs = pipe.predict_proba(X_sample)[:, 1]
top_idx = probs.argmax()
print(f"Explaining sample row with predicted purchase probability: {probs[top_idx]:.2%}")

plt.figure(figsize=(10, 6))
shap.plots.waterfall(shap_values[top_idx], max_display=12, show=False)
plt.tight_layout()
plt.savefig(REPORTS_DIR / "shap_local_waterfall.png", dpi=150)
plt.close()

print("Saved 3 SHAP plots to:", REPORTS_DIR)