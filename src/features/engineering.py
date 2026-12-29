from typing import List
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES: List[str] = [
    "Total_Pages",
    "Total_Duration",
    "Avg_Time_Per_Product_Page",
    "Product_Page_Ratio",
]


def add_behavioural_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create session engagement features without mutating the input DataFrame."""
    out = df.copy()
    if "Weekend" in out.columns:
        out["Weekend"] = out["Weekend"].astype(int)

    out["Total_Pages"] = (
        out["Administrative"] + out["Informational"] + out["ProductRelated"]
    )
    out["Total_Duration"] = (
        out["Administrative_Duration"]
        + out["Informational_Duration"]
        + out["ProductRelated_Duration"]
    )
    out["Avg_Time_Per_Product_Page"] = out["ProductRelated_Duration"] / (
        out["ProductRelated"] + 1
    )
    out["Product_Page_Ratio"] = out["ProductRelated"] / (out["Total_Pages"] + 1)
    return out


class BehaviouralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer for session feature engineering."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return add_behavioural_features(X)