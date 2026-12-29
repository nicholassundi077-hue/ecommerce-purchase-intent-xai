import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import load_settings
from src.data.data_loader import load_sessions_data
from src.explain.explainer import PurchaseIntentExplainer

st.set_page_config(
    page_title="Purchase-Intent XAI Dashboard",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource
def get_resources():
    cfg = load_settings()
    explainer = PurchaseIntentExplainer(cfg)
    with open(cfg.paths.metadata_artifact, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return cfg, explainer, metadata


@st.cache_data
def get_data():
    return load_sessions_data()


cfg, explainer, metadata = get_resources()
df = get_data()
threshold = float(metadata["best_threshold"])

st.sidebar.title("Navigation")
section = st.sidebar.radio(
    "Go to",
    [
        "1. Project Overview",
        "2. Live Session Scoring",
        "3. Funnel & Cohort Analytics",
        "4. Model Comparison",
        "5. Explainability (SHAP & LIME)",
        "6. System & Metrics Panel",
    ],
)

st.title("🛒 E-Commerce Purchase-Intent Prediction (XAI)")

# --- Section 1: Overview ---
if section == "1. Project Overview":
    st.subheader("Executive Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Sessions", f"{len(df):,}")
    c2.metric("Conversion Rate", f"{df['Converted'].mean():.2%}")
    c3.metric("Winning Model", metadata["best_model"].upper())
    c4.metric("Optimal Threshold", f"{threshold:.2f}")

    st.markdown(
        """
        This production-style capstone predicts whether an online shopping session will end in a purchase,
        explains **why** using **SHAP** and **LIME**, and balances revenue capture against intervention cost
        using a value-based decision threshold rather than defaulting to `0.50`.
        """
    )
    st.info(
        f"**Business Assumption:** Conversion value = `₹{metadata['conversion_value']:.0f}` | "
        f"Intervention cost = `₹{metadata['intervention_cost']:.0f}`."
    )

# --- Section 2: Live Session Scoring ---
elif section == "2. Live Session Scoring":
    st.subheader("Simulate & Score a Live Visitor Session")
    col_l, col_r = st.columns(2)
    with col_l:
        page_values = st.slider("PageValues", 0.0, 100.0, 15.0, step=0.5)
        product_related = st.slider("ProductRelated Pages", 0, 150, 20)
        product_duration = st.slider("ProductRelated Duration (sec)", 0.0, 5000.0, 600.0, step=10.0)
        admin_pages = st.slider("Administrative Pages", 0, 20, 2)
        admin_duration = st.slider("Administrative Duration (sec)", 0.0, 1000.0, 60.0, step=10.0)
        info_pages = st.slider("Informational Pages", 0, 10, 1)
        info_duration = st.slider("Informational Duration (sec)", 0.0, 500.0, 20.0, step=5.0)
    with col_r:
        bounce_rates = st.slider("BounceRates", 0.0, 0.2, 0.02, step=0.005)
        exit_rates = st.slider("ExitRates", 0.0, 0.2, 0.04, step=0.005)
        special_day = st.slider("SpecialDay", 0.0, 1.0, 0.0, step=0.2)
        month = st.selectbox("Month", sorted(df["Month"].unique()))
        visitor_type = st.selectbox("VisitorType", sorted(df["VisitorType"].unique()))
        weekend = st.checkbox("Weekend Visit", value=False)
        os_id = st.selectbox("OperatingSystems ID", sorted(df["OperatingSystems"].unique()))
        browser_id = st.selectbox("Browser ID", sorted(df["Browser"].unique()))
        region_id = st.selectbox("Region ID", sorted(df["Region"].unique()))
        traffic_id = st.selectbox("TrafficType ID", sorted(df["TrafficType"].unique()))

    session_df = pd.DataFrame(
        [
            {
                "Administrative": admin_pages,
                "Administrative_Duration": admin_duration,
                "Informational": info_pages,
                "Informational_Duration": info_duration,
                "ProductRelated": product_related,
                "ProductRelated_Duration": product_duration,
                "BounceRates": bounce_rates,
                "ExitRates": exit_rates,
                "PageValues": page_values,
                "SpecialDay": special_day,
                "Month": month,
                "OperatingSystems": os_id,
                "Browser": browser_id,
                "Region": region_id,
                "TrafficType": traffic_id,
                "VisitorType": visitor_type,
                "Weekend": weekend,
            }
        ]
    )

    prob = float(explainer.pipeline.predict_proba(session_df)[0, 1])
    pred_label = "Likely to Purchase" if prob >= threshold else "Unlikely to Purchase"

    m1, m2, m3 = st.columns(3)
    m1.metric("Conversion Probability", f"{prob:.1%}")
    m2.metric("Prediction", pred_label)
    m3.metric("Threshold Used", f"{threshold:.2f}")

    if prob >= 0.75:
        st.success("**Action:** High Intent — Fast-track checkout & highlight express delivery.")
    elif prob >= 0.40:
        st.warning("**Action:** Hesitant Intent — Trigger a 10% discount popup.")
    else:
        st.info("**Action:** Low Intent — Show a product discovery banner.")

    st.subheader("Local SHAP Explanation")
    _, shap_exp = explainer.explain_shap_local(session_df, top_k=8)
    fig, _ = plt.subplots(figsize=(9, 4.5))
    shap.plots.waterfall(shap_exp, max_display=10, show=False)
    st.pyplot(fig, clear_figure=True)

# --- Section 3: Funnel & Cohort Analytics ---
elif section == "3. Funnel & Cohort Analytics":
    st.subheader("Conversion Rate by Month & Visitor Type")
    col1, col2 = st.columns(2)
    month_conv = df.groupby("Month", as_index=False)["Converted"].mean()
    fig_m = px.bar(month_conv, x="Month", y="Converted", title="Conversion Rate by Month")
    col1.plotly_chart(fig_m, use_container_width=True)

    vis_conv = df.groupby("VisitorType", as_index=False)["Converted"].mean()
    fig_v = px.bar(vis_conv, x="VisitorType", y="Converted", title="Conversion Rate by Visitor Type")
    col2.plotly_chart(fig_v, use_container_width=True)

    st.subheader("Engagement Comparison (Buyers vs Non-Buyers)")
    fig_pv = px.box(df, x="Converted", y="PageValues", title="PageValues Distribution by Conversion")
    st.plotly_chart(fig_pv, use_container_width=True)

# --- Section 4: Model Comparison ---
elif section == "4. Model Comparison":
    st.subheader("Six-Model Stratified CV Benchmark")
    rows = []
    for name, metrics in metadata["all_models"].items():
        rows.append(
            {
                "Model": name,
                "Test PR-AUC": metrics["test_pr_auc"],
                "CV PR-AUC (Mean)": metrics["cv_pr_auc_mean"],
                "ROC-AUC": metrics["test_roc_auc"],
                "Recall": metrics["test_recall"],
                "Precision": metrics["test_precision"],
                "F1-Score": metrics["test_f1"],
                "Accuracy": metrics["test_accuracy"],
                "Threshold": metrics["optimal_threshold"],
                "Expected Net Value": metrics["expected_net_value"],
            }
        )
    comp_df = pd.DataFrame(rows).sort_values("Test PR-AUC", ascending=False)
    st.dataframe(comp_df, use_container_width=True)

    fig_cmp = px.bar(
        comp_df,
        x="Model",
        y=["Test PR-AUC", "ROC-AUC", "Recall"],
        barmode="group",
        title="Model Comparison (Imbalance-Aware Metrics First)",
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

# --- Section 5: Explainability (SHAP & LIME) ---
elif section == "5. Explainability (SHAP & LIME)":
    st.subheader("Global SHAP Importance")
    bar_img = cfg.paths.reports_dir / "shap_feature_importance_bar.png"
    bee_img = cfg.paths.reports_dir / "shap_summary_beeswarm.png"
    c1, c2 = st.columns(2)
    if bar_img.exists():
        c1.image(str(bar_img), caption="Mean |SHAP| Feature Importance")
    if bee_img.exists():
        c2.image(str(bee_img), caption="SHAP Summary Beeswarm Plot")

    st.subheader("Independent Local Check (LIME)")
    row_idx = st.number_input("Select dataset row index to explain with LIME", 0, len(df) - 1, 0)
    if st.button("Run LIME Explanation"):
        sample_row = df.drop(columns=[cfg.ml.target_col]).iloc[[int(row_idx)]]
        lime_res = explainer.explain_lime_local(sample_row, num_features=8)
        st.dataframe(pd.DataFrame(lime_res), use_container_width=True)

# --- Section 6: System & Metrics Panel ---
else:
    st.subheader("System & Artifact Diagnostics")
    best_metrics = metadata["all_models"][metadata["best_model"]]
    st.json(
        {
            "best_model": metadata["best_model"],
            "model_artifact": str(cfg.paths.model_artifact.name),
            "threshold": metadata["best_threshold"],
            "confusion_matrix": best_metrics["confusion_matrix"],
            "test_pr_auc": best_metrics["test_pr_auc"],
            "test_roc_auc": best_metrics["test_roc_auc"],
            "mlflow_uri": cfg.paths.mlflow_tracking_uri,
        }
    )
    st.caption("Dashboard loads cached artifacts only—never retrains on load.")