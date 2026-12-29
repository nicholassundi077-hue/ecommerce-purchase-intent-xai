from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.config.settings import Settings, load_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def load_sessions_data(
    csv_path: Optional[Path] = None,
    settings: Optional[Settings] = None,
) -> pd.DataFrame:
    """Load ecommerce sessions CSV and validate expected schema.

    Args:
        csv_path: Optional override path to the CSV file.
        settings: Optional pre-loaded Settings instance.

    Returns:
        Validated pandas DataFrame.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If required columns are missing or DataFrame is empty.
    """
    cfg = settings or load_settings()
    path = csv_path or cfg.paths.raw_data

    if not path.exists():
        logger.error("Dataset file not found at %s", path)
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset at {path} is empty.")

    expected_cols: List[str] = (
        cfg.ml.numeric_cols
        + cfg.ml.categorical_cols
        + cfg.ml.boolean_cols
        + [cfg.ml.target_col]
    )
    missing_cols = [col for col in expected_cols if col not in df.columns]
    if missing_cols:
        logger.error("Missing required columns: %s", missing_cols)
        raise ValueError(f"Missing required columns in dataset: {missing_cols}")

    null_total = int(df.isnull().sum().sum())
    dup_total = int(df.duplicated().sum())
    conversion_rate = float(df[cfg.ml.target_col].mean())

    logger.info(
        "Loaded dataset: rows=%d, cols=%d, nulls=%d, duplicates=%d, conversion_rate=%.2f%%",
        df.shape[0],
        df.shape[1],
        null_total,
        dup_total,
        conversion_rate * 100,
    )
    return df


if __name__ == "__main__":
    load_sessions_data()