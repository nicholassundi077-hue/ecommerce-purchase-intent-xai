# Model Card — E-Commerce Purchase-Intent Prediction

## Model Details
- **Selected Model:** CatBoost Classifier (selected via 6-model stratified CV comparison: Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost)
- **Dataset:** 12,000 anonymised online shopping sessions (`15.72%` conversion rate, `0` missing values, `0` duplicates)
- **Preprocessing:** Reusable scikit-learn `Pipeline` with `BehaviouralFeatureEngineer` (`Total_Pages`, `Total_Duration`, `Avg_Time_Per_Product_Page`, `Product_Page_Ratio`), `RobustScaler` for skewed numeric/duration columns, and `OneHotEncoder(handle_unknown="ignore")` for categorical columns including integer-coded IDs (`OperatingSystems`, `Browser`, `Region`, `TrafficType`).
- **Decision Threshold:** Value-based threshold (`0.52`) tuned using `conversion_value = 100.0` and `intervention_cost = 10.0` instead of defaulting to `0.50`.

## Evaluation Summary (Test Set)
- **PR-AUC:** `0.8663` (primary metric for imbalanced conversion data)
- **ROC-AUC:** `0.9721`
- **Recall (Buying Class):** `0.9337`
- **F1-Score:** `0.7586`

## Intended Use & Responsible Framing
- **Intended Use:** Real-time session scoring and CRO analytics to prioritize retention nudges (e.g., discount popups or free-shipping banners) for hesitant visitors.
- **Out-of-Scope / Misuse:** Must not be used to tie predictions to personally identifiable information (PII), perform discriminatory pricing, or automate high-stakes consumer decisions.

## Key Limitations & Leakage Notice (`PageValues`)
- **`PageValues` Dominance:** Global SHAP analysis shows `PageValues` is the strongest driver of predictions. In real-world deployment, `PageValues` reflects pages visited close to checkout—if scoring very early in a session, this feature may be zero or unavailable. A future iteration should benchmark an ablation model without `PageValues` for early-session scoring.
- **Synthetic/Historical Scope:** Trained on a single 12,000-row snapshot; performance should be monitored for seasonal and catalog drift.
