"""FastAPI service for the trained model. Run: uvicorn app:app --reload"""
import os
from contextlib import asynccontextmanager

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

N_FEATURES = 10
MAX_BATCH = 1000


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid")
    features: list[FiniteFloat] = Field(min_length=N_FEATURES, max_length=N_FEATURES)


class Batch(BaseModel):
    records: list[Record] = Field(min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    probability: float
    label: int
    threshold: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup. Only load model files that you trust."""
    path = os.getenv("MODEL_PATH", "models/model.joblib")
    app.state.bundle = joblib.load(path) if os.path.exists(path) else None
    yield


app = FastAPI(title="W4D4 Model Serving", version="1.0.0", lifespan=lifespan)


def score(request: Request, records: list[Record]) -> list[Prediction]:
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(503, "Model not loaded. Run train.py, then restart.")
    X = np.array([r.features for r in records])
    threshold = bundle["threshold"]
    return [Prediction(probability=float(p), label=int(p >= threshold), threshold=threshold)
            for p in bundle["model"].predict_proba(X)[:, 1]]


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": request.app.state.bundle is not None}


@app.get("/model-info")
def model_info(request: Request):
    bundle = request.app.state.bundle
    if bundle is None:
        raise HTTPException(503, "Model not loaded.")
    return {k: bundle[k] for k in ("strategy", "threshold", "n_features", "test_metrics")}


# Plain "def" lets FastAPI run CPU-bound inference in its thread pool.
@app.post("/predict", response_model=Prediction)
def predict(record: Record, request: Request):
    return score(request, [record])[0]


@app.post("/predict/batch", response_model=list[Prediction])
def predict_batch(batch: Batch, request: Request):
    return score(request, batch.records)
