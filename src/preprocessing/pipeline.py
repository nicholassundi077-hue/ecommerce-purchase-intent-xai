from typing import List
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

from src.config.settings import Settings
from src.features.engineering import BehaviouralFeatureEngineer, ENGINEERED_FEATURES


def build_preprocessor(settings: Settings) -> ColumnTransformer:
    """Build a ColumnTransformer for numeric and categorical session features."""
    numeric_features: List[str] = (
        settings.ml.numeric_cols + settings.ml.boolean_cols + ENGINEERED_FEATURES
    )
    categorical_features: List[str] = settings.ml.categorical_cols

    return ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def build_full_pipeline(model, settings: Settings) -> Pipeline:
    """Wrap feature engineering, preprocessing, and estimator into one Pipeline."""
    return Pipeline(
        steps=[
            ("features", BehaviouralFeatureEngineer()),
            ("prep", build_preprocessor(settings)),
            ("model", model),
        ]
    )