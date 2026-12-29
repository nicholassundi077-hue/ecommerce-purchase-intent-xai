import json
from typing import Any, Dict, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config.settings import Settings, load_settings
from src.data.data_loader import load_sessions_data
from src.preprocessing.pipeline import build_full_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def find_optimal_business_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    conversion_value: float,
    intervention_cost: float,
) -> Tuple[float, float]:
    """Select the probability threshold maximizing expected net business value.

    Net Value = (TP * conversion_value) - ((TP + FP) * intervention_cost)
    """
    best_threshold = 0.5
    best_value = -np.inf

    for threshold in np.linspace(0.05, 0.95, 91):
        preds = (y_prob >= threshold).astype(int)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        net_value = (tp * conversion_value) - ((tp + fp) * intervention_cost)
        if net_value > best_value:
            best_value = net_value
            best_threshold = float(round(threshold, 2))

    return best_threshold, float(round(best_value, 2))


class PurchaseIntentTrainer:
    """Trains, compares, logs, and persists six purchase-intent classifiers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.random_state = settings.ml.random_state

    def _get_models(self, scale_pos_weight: float) -> Dict[str, Any]:
        rs = self.random_state
        return {
            "logistic_regression": LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=rs
            ),
            "decision_tree": DecisionTreeClassifier(
                max_depth=6, class_weight="balanced", random_state=rs
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                class_weight="balanced",
                random_state=rs,
                n_jobs=-1,
            ),
            "xgboost": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=rs,
                n_jobs=-1,
            ),
            "lightgbm": LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                scale_pos_weight=scale_pos_weight,
                random_state=rs,
                verbose=-1,
            ),
            "catboost": CatBoostClassifier(
                iterations=250,
                depth=6,
                learning_rate=0.05,
                auto_class_weights="Balanced",
                random_seed=rs,
                verbose=0,
                allow_writing_files=False,
            ),
        }

    def run(self) -> Dict[str, Any]:
        df = load_sessions_data(settings=self.settings)
        target = self.settings.ml.target_col
        X = df.drop(columns=[target])
        y = df[target].astype(int)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.settings.ml.test_size,
            random_state=self.random_state,
            stratify=y,
        )

        neg_count = int((y_train == 0).sum())
        pos_count = int((y_train == 1).sum())
        scale_pos_weight = neg_count / max(pos_count, 1)

        cv = StratifiedKFold(
            n_splits=self.settings.ml.cv_folds,
            shuffle=True,
            random_state=self.random_state,
        )

        mlflow.set_tracking_uri(self.settings.paths.mlflow_tracking_uri)
        mlflow.set_experiment("ecommerce_purchase_intent")

        results: Dict[str, Dict[str, Any]] = {}
        best_name = ""
        best_pr_auc = -1.0
        best_pipeline = None

        for name, estimator in self._get_models(scale_pos_weight).items():
            logger.info("Training model: %s", name)
            pipe = build_full_pipeline(estimator, self.settings)

            cv_pr_auc = cross_val_score(
                pipe, X_train, y_train, cv=cv, scoring="average_precision", n_jobs=-1
            )
            pipe.fit(X_train, y_train)
            y_prob = pipe.predict_proba(X_test)[:, 1]

            threshold, expected_value = find_optimal_business_threshold(
                y_test.to_numpy(),
                y_prob,
                self.settings.business.conversion_value,
                self.settings.business.intervention_cost,
            )
            y_pred = (y_prob >= threshold).astype(int)

            metrics = {
                "cv_pr_auc_mean": round(float(cv_pr_auc.mean()), 4),
                "cv_pr_auc_std": round(float(cv_pr_auc.std()), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "test_recall": round(float(recall_score(y_test, y_pred)), 4),
                "test_precision": round(float(precision_score(y_test, y_pred)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "optimal_threshold": threshold,
                "expected_net_value": expected_value,
                "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            }
            results[name] = metrics

            with mlflow.start_run(run_name=name):
                mlflow.log_param("model_name", name)
                mlflow.log_param("optimal_threshold", threshold)
                mlflow.log_metrics(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
                )

            logger.info(
                "%s | PR-AUC=%.4f (CV=%.4f) | ROC-AUC=%.4f | Recall=%.4f | F1=%.4f | Thr=%.2f",
                name,
                metrics["test_pr_auc"],
                metrics["cv_pr_auc_mean"],
                metrics["test_roc_auc"],
                metrics["test_recall"],
                metrics["test_f1"],
                threshold,
            )

            if metrics["test_pr_auc"] > best_pr_auc:
                best_pr_auc = metrics["test_pr_auc"]
                best_name = name
                best_pipeline = pipe

        # Persist best pipeline and metadata
        self.settings.paths.model_artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipeline, self.settings.paths.model_artifact)

        metadata = {
            "best_model": best_name,
            "best_threshold": results[best_name]["optimal_threshold"],
            "best_test_pr_auc": best_pr_auc,
            "conversion_value": self.settings.business.conversion_value,
            "intervention_cost": self.settings.business.intervention_cost,
            "all_models": results,
        }
        with open(self.settings.paths.metadata_artifact, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        logger.info(
            "Saved best model (%s, PR-AUC=%.4f, threshold=%.2f) to %s",
            best_name,
            best_pr_auc,
            metadata["best_threshold"],
            self.settings.paths.model_artifact,
        )
        return metadata


if __name__ == "__main__":
    cfg = load_settings()
    PurchaseIntentTrainer(cfg).run()