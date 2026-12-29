import json
from contextlib import asynccontextmanager
from typing import Any, Dict

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.api.schemas import PredictionResponse, SessionPayload
from src.config.settings import load_settings
from src.explain.explainer import PurchaseIntentExplainer
from src.utils.logger import get_logger

logger = get_logger(__name__)
state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_settings()
    logger.info("Loading model pipeline and SHAP explainer at startup...")
    explainer = PurchaseIntentExplainer(cfg)

    with open(cfg.paths.metadata_artifact, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    state["settings"] = cfg
    state["explainer"] = explainer
    state["metadata"] = metadata
    logger.info(
        "API ready | best_model=%s | threshold=%.2f",
        metadata["best_model"],
        metadata["best_threshold"],
    )
    yield
    state.clear()


app = FastAPI(
    title="E-Commerce Purchase-Intent Prediction API (XAI)",
    version="1.0.0",
    description="Predicts online shopping session conversion probability with local SHAP explanations.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Readiness probe for deployment and monitoring."""
    metadata = state.get("metadata", {})
    return {
        "status": "ok",
        "model": metadata.get("best_model", "unloaded"),
        "threshold": metadata.get("best_threshold", None),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_session(payload: SessionPayload) -> PredictionResponse:
    """Score a single browsing session and return top SHAP contributors."""
    explainer: PurchaseIntentExplainer | None = state.get("explainer")
    metadata: Dict[str, Any] | None = state.get("metadata")

    if explainer is None or metadata is None:
        raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    session_df = pd.DataFrame([payload.model_dump()])
    prob = float(explainer.pipeline.predict_proba(session_df)[0, 1])
    threshold = float(metadata["best_threshold"])
    pred = int(prob >= threshold)

    distance = abs(prob - threshold)
    confidence = "High" if distance >= 0.25 else "Medium" if distance >= 0.10 else "Low"

    if prob >= 0.75:
        action = "High Intent: Fast-track checkout & highlight express delivery."
    elif prob >= 0.40:
        action = "Hesitant Intent: Trigger a 10% discount popup to recover conversion."
    else:
        action = "Low Intent: Show a product discovery banner or best-sellers."

    contributors, _ = explainer.explain_shap_local(session_df, top_k=5)

    logger.info(
        "Scored session | prob=%.4f | pred=%d | threshold=%.2f | confidence=%s",
        prob,
        pred,
        threshold,
        confidence,
    )

    return PredictionResponse(
        prediction=pred,
        label="Likely to Purchase" if pred == 1 else "Unlikely to Purchase",
        conversion_probability=round(prob, 4),
        threshold_used=threshold,
        confidence=confidence,
        recommended_action=action,
        top_contributors=contributors,
    )