import pandas as pd
from fastapi.testclient import TestClient

from src.api.main import app
from src.config.settings import load_settings
from src.data.data_loader import load_sessions_data
from src.features.engineering import add_behavioural_features


def test_data_loader_schema():
    cfg = load_settings()
    df = load_sessions_data(settings=cfg)
    assert not df.empty
    assert cfg.ml.target_col in df.columns
    assert df.isnull().sum().sum() == 0


def test_feature_engineering_adds_columns():
    cfg = load_settings()
    df = load_sessions_data(settings=cfg).head(5)
    transformed = add_behavioural_features(df)
    for col in [
        "Total_Pages",
        "Total_Duration",
        "Avg_Time_Per_Product_Page",
        "Product_Page_Ratio",
    ]:
        assert col in transformed.columns


def test_api_health_and_predict():
    payload = {
        "Administrative": 2,
        "Administrative_Duration": 60.0,
        "Informational": 1,
        "Informational_Duration": 20.0,
        "ProductRelated": 20,
        "ProductRelated_Duration": 600.0,
        "BounceRates": 0.02,
        "ExitRates": 0.04,
        "PageValues": 15.0,
        "SpecialDay": 0.0,
        "Month": "Nov",
        "OperatingSystems": 2,
        "Browser": 2,
        "Region": 1,
        "TrafficType": 2,
        "VisitorType": "Returning_Visitor",
        "Weekend": False,
    }
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        pred = client.post("/predict", json=payload)
        assert pred.status_code == 200
        body = pred.json()
        assert 0.0 <= body["conversion_probability"] <= 1.0
        assert len(body["top_contributors"]) > 0