from dataclasses import dataclass
from pathlib import Path
from typing import List
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "src" / "config" / "config.yaml"


@dataclass(frozen=True)
class PathsConfig:
    raw_data: Path
    data_dictionary: Path
    model_artifact: Path
    metadata_artifact: Path
    reports_dir: Path
    mlflow_tracking_uri: str


@dataclass(frozen=True)
class MLConfig:
    target_col: str
    test_size: float
    random_state: int
    cv_folds: int
    categorical_cols: List[str]
    boolean_cols: List[str]
    numeric_cols: List[str]


@dataclass(frozen=True)
class BusinessConfig:
    conversion_value: float
    intervention_cost: float


@dataclass(frozen=True)
class Settings:
    paths: PathsConfig
    ml: MLConfig
    business: BusinessConfig


def load_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> Settings:
    """Load and validate project settings from a YAML file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as file:
        raw = yaml.safe_load(file)

    paths = PathsConfig(
        raw_data=PROJECT_ROOT / raw["paths"]["raw_data"],
        data_dictionary=PROJECT_ROOT / raw["paths"]["data_dictionary"],
        model_artifact=PROJECT_ROOT / raw["paths"]["model_artifact"],
        metadata_artifact=PROJECT_ROOT / raw["paths"]["metadata_artifact"],
        reports_dir=PROJECT_ROOT / raw["paths"]["reports_dir"],
        mlflow_tracking_uri=raw["paths"]["mlflow_tracking_uri"],
    )
    ml = MLConfig(**raw["ml"])
    business = BusinessConfig(**raw["business"])

    return Settings(paths=paths, ml=ml, business=business)