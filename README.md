# E-Commerce Purchase-Intent Prediction with Explainable AI (XAI)

An end-to-end, production-style machine learning system that predicts whether an online shopping session will end in a purchase, explains individual and global predictions with **SHAP** and **LIME**, and serves real-time insights through a **FastAPI** service and a **6-section Streamlit dashboard**.

---

## Quick Start URLs

| Service | Command to Run | URL to Open |
| :--- | :--- | :--- |
| **FastAPI (Swagger Docs & Live API)** | `uvicorn src.api.main:app --reload` | http://127.0.0.1:8000/docs |
| **API Health Check** | *(same as above)* | http://127.0.0.1:8000/health |
| **Streamlit Dashboard (6 Sections)** | `streamlit run dashboard/app.py` | http://localhost:8501 |
| **MLflow Experiment UI** | `mlflow ui --backend-store-uri sqlite:///mlflow.db` | http://127.0.0.1:5000 |

---

## Project Structure

```text
E-commerce purchase intent/
├── dataset/
│   ├── ecommerce_sessions.csv      # 12,000 sessions, 18 columns (17 features + target)
│   └── data_dictionary.csv         # Column descriptions
├── notebooks/
│   ├── 01_eda_and_train.py         # Standalone exploratory / prototype script
│   └── 02_shap_explainability.py   # Standalone SHAP report generator
├── src/
│   ├── config/
│   │   ├── config.yaml             # Paths, seed, feature lists, business assumptions
│   │   └── settings.py             # Typed YAML settings loader
│   ├── data/
│   │   └── data_loader.py          # CSV ingestion + schema validation + logging
│   ├── features/
│   │   └── engineering.py          # Behavioural feature engineering transformer
│   ├── preprocessing/
│   │   └── pipeline.py             # Leak-free ColumnTransformer + Pipeline builder
│   ├── models/
│   │   └── trainer.py              # OOP 6-model trainer, CV, threshold tuning, MLflow
│   ├── explain/
│   │   └── explainer.py            # Reusable SHAP (global/local) & LIME wrapper
│   ├── api/
│   │   ├── main.py                 # FastAPI app (/health, /predict, lifespan loading)
│   │   └── schemas.py              # Pydantic request/response schemas
│   └── utils/
│       └── logger.py               # Centralized logging utility
├── dashboard/
│   └── app.py                      # 6-section interactive Streamlit dashboard
├── models/
│   ├── best_model_pipeline.joblib  # Saved winning CatBoost + preprocessing pipeline
│   └── model_metadata.json         # Metrics, threshold, and comparison results
├── reports/                        # Saved SHAP charts & dashboard screenshots
├── tests/
│   └── test_pipeline.py            # pytest suite (data, features, API endpoints)
├── docker/
│   └── Dockerfile                  # Container image for API & dashboard
├── .github/workflows/
│   └── ci.yml                      # GitHub Actions CI (pytest + Docker build)
├── docs/
│   ├── model_card.md               # Intended use, metrics, PageValues leakage note
│   └── aws_deployment.md           # ECR / EC2 / ECS deployment notes
├── docker-compose.yml              # Runs API + dashboard stack locally
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md