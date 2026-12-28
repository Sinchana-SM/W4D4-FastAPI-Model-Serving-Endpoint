"""Compare imbalance strategies, track each in MLflow, and save the best model."""
from pathlib import Path

import joblib
import mlflow
import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
N_FEATURES = 10
MODEL_PATH = Path("models/model.joblib")


def make_data():
    """Synthetic binary data with roughly 5% positives."""
    return make_classification(
        n_samples=10_000, n_features=N_FEATURES, n_informative=6,
        weights=[0.95], random_state=SEED,
    )


def build_pipeline(strategy: str) -> Pipeline:
    """Samplers in an imblearn Pipeline run only during fit, which avoids leakage."""
    steps = [("scale", StandardScaler())]
    if strategy == "smote":
        steps.append(("sample", SMOTE(random_state=SEED)))
    elif strategy == "undersample":
        steps.append(("sample", RandomUnderSampler(random_state=SEED)))
    weight = "balanced" if strategy == "class_weight" else None
    steps.append(("clf", LogisticRegression(class_weight=weight, max_iter=1000)))
    return Pipeline(steps)


def best_threshold(y_true, proba) -> float:
    """Return the probability threshold that maximises F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    # The last precision/recall point has no matching threshold.
    p, r = precision[:-1], recall[:-1]
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(thresholds[np.argmax(f1)])


def evaluate(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred)),
    }


def train(model_path: Path = MODEL_PATH, tracking_uri: str = "sqlite:///mlflow.db") -> dict:
    X, y = make_data()
    # 60% train, 20% validation (threshold and model choice), 20% test (final report).
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("w4d4-imbalance")
    best = None
    for strategy in ("baseline", "class_weight", "smote", "undersample"):
        model = build_pipeline(strategy).fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        threshold = best_threshold(y_val, val_proba)
        metrics = evaluate(y_val, val_proba, threshold)

        with mlflow.start_run(run_name=strategy):
            mlflow.log_params({"strategy": strategy, "threshold": threshold})
            mlflow.log_metrics({f"val_{k}": v for k, v in metrics.items()})

        print(f"{strategy:13s} threshold={threshold:.3f} "
              + " ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
        if best is None or metrics["f1"] > best["val_f1"]:
            best = {"model": model, "strategy": strategy,
                    "threshold": threshold, "val_f1": metrics["f1"]}

    test_metrics = evaluate(y_test, best["model"].predict_proba(X_test)[:, 1], best["threshold"])
    with mlflow.start_run(run_name=f"final-{best['strategy']}"):
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({**best, "n_features": N_FEATURES, "test_metrics": test_metrics}, model_path)
    print(f"Saved {best['strategy']} to {model_path}; test: {test_metrics}")
    return best


if __name__ == "__main__":
    train()
