import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import app
from train import best_threshold, train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Train into a temporary folder so tests never touch real artifacts."""
    tmp = tmp_path_factory.mktemp("run")
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)  # keeps MLflow artifacts inside the temp folder
        train(tmp / "model.joblib", f"sqlite:///{tmp}/mlflow.db")
        mp.setenv("MODEL_PATH", str(tmp / "model.joblib"))
        with TestClient(app) as c:
            yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_model_info(client):
    assert client.get("/model-info").json()["n_features"] == 10


def test_predict(client):
    body = client.post("/predict", json={"features": [0.1] * 10}).json()
    assert 0 <= body["probability"] <= 1
    assert body["label"] == int(body["probability"] >= body["threshold"])


def test_batch(client):
    res = client.post("/predict/batch", json={"records": [{"features": [0.0] * 10}] * 3})
    assert res.status_code == 200 and len(res.json()) == 3


@pytest.mark.parametrize("payload", [
    {"features": [1.0] * 9},
    {"features": ["a"] * 10},
    {"features": [1.0] * 10, "extra": 1},
    {},
])
def test_invalid_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422


def test_empty_batch(client):
    assert client.post("/predict/batch", json={"records": []}).status_code == 422


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "none.joblib"))
    with TestClient(app) as c:
        assert c.post("/predict", json={"features": [0.0] * 10}).status_code == 503


def test_best_threshold():
    y = np.array([0, 0, 0, 1, 1])
    assert best_threshold(y, np.array([0.1, 0.2, 0.3, 0.7, 0.9])) == pytest.approx(0.7)
