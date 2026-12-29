from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.config.settings import Settings, load_settings
from src.data.data_loader import load_sessions_data
from src.utils.logger import get_logger

logger = get_logger(__name__)


class PurchaseIntentExplainer:

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.pipeline = joblib.load(self.settings.paths.model_artifact)
        self.feature_engineer = self.pipeline.named_steps["features"]
        self.preprocessor = self.pipeline.named_steps["prep"]
        self.model = self.pipeline.named_steps["model"]

        self.feature_names: List[str] = [
            name.replace("num__", "").replace("cat__", "")
            for name in self.preprocessor.get_feature_names_out()
        ]
        self.shap_explainer = shap.TreeExplainer(self.model)
        self._lime_explainer: LimeTabularExplainer | None = None
        logger.info("Initialized PurchaseIntentExplainer with %d features", len(self.feature_names))

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        engineered = self.feature_engineer.transform(df)
        transformed = self.preprocessor.transform(engineered)
        return pd.DataFrame(transformed, columns=self.feature_names)

    def explain_shap_local(
        self, session_df: pd.DataFrame, top_k: int = 8
    ) -> Tuple[List[Dict[str, Any]], Any]:
        """Return top contributing features and raw SHAP Explanation for one session."""
        X_trans = self._transform(session_df)
        shap_vals = self.shap_explainer(X_trans)
        values = shap_vals.values[0]
        if values.ndim > 1:
            values = values[:, 1]

        pairs = sorted(
            zip(self.feature_names, values),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_k]

        contributors = [
            {
                "feature": name,
                "shap_value": round(float(val), 4),
                "direction": "increases_purchase_intent" if val > 0 else "decreases_purchase_intent",
            }
            for name, val in pairs
        ]
        return contributors, shap_vals[0]

    def _get_lime_explainer(self) -> LimeTabularExplainer:
        if self._lime_explainer is None:
            raw_df = load_sessions_data(settings=self.settings)
            X_bg = raw_df.drop(columns=[self.settings.ml.target_col]).sample(
                n=min(500, len(raw_df)), random_state=self.settings.ml.random_state
            )
            X_bg_trans = self._transform(X_bg).to_numpy()
            self._lime_explainer = LimeTabularExplainer(
                training_data=X_bg_trans,
                feature_names=self.feature_names,
                class_names=["No Purchase", "Purchase"],
                mode="classification",
                random_state=self.settings.ml.random_state,
            )
        return self._lime_explainer

    def explain_lime_local(self, session_df: pd.DataFrame, num_features: int = 8) -> List[Dict[str, Any]]:
        
        explainer = self._get_lime_explainer()
        X_row = self._transform(session_df).to_numpy()[0]
        exp = explainer.explain_instance(
            data_row=X_row,
            predict_fn=lambda arr: self.model.predict_proba(arr),
            num_features=num_features,
        )
        return [
            {
                "rule": rule,
                "weight": round(float(weight), 4),
                "direction": "increases_purchase_intent" if weight > 0 else "decreases_purchase_intent",
            }
            for rule, weight in exp.as_list()
        ]


if __name__ == "__main__":
    cfg = load_settings()
    df = load_sessions_data(settings=cfg)
    sample = df.drop(columns=[cfg.ml.target_col]).iloc[[0]]

    exp = PurchaseIntentExplainer(cfg)
    shap_top, _ = exp.explain_shap_local(sample, top_k=5)
    lime_top = exp.explain_lime_local(sample, num_features=5)

    logger.info("Sample SHAP top 5: %s", shap_top)
    logger.info("Sample LIME top 5: %s", lime_top)