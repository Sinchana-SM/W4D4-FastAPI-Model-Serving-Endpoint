# W4D4: FastAPI Model Serving Endpoint

Trains a classifier on imbalanced synthetic data (about 5% positives), compares
baseline, class weighting, SMOTE and undersampling with a tuned threshold,
tracks runs in MLflow, and serves the best model with FastAPI.

## Run
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python train.py
    uvicorn app:app --reload          # docs at http://127.0.0.1:8000/docs
    pytest -q
    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Endpoints
| Method | Path | Purpose |
|---|---|---|
| GET | /health | Status and whether the model loaded |
| GET | /model-info | Strategy, threshold, test metrics |
| POST | /predict | Score one record of 10 features |
| POST | /predict/batch | Score 1 to 1000 records |

## Example
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
      -d '{"features":[0,0,0,0,0,0,0,0,0,0]}'

## Notes
- Sampling happens only on training data.
- The threshold and strategy are chosen on validation data; test data is used once.
- Scope: this task uses MLflow and MLOps basics. CrewAI, LangGraph and Ragas
  target agent and LLM work, so they are not used here.
