"""
Model training, hyperparameter tuning, evaluation and persistence.

Three classifiers are trained (Logistic Regression, Random Forest,
XGBoost). The best one — by validation accuracy — is then refined with
GridSearchCV and saved to disk along with the fitted scaler and the
categorical encoders, so the Streamlit app can reuse them for live
predictions without re-running training.
"""

from __future__ import annotations

import os
import joblib
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
)

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:  # pragma: no cover - safety net if xgboost is missing
    HAS_XGB = False

from .preprocessing import load_data, preprocess


MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "best_model.joblib")


def _build_models() -> dict:
    """Return the catalogue of candidate classifiers."""
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    return models


def evaluate_model(model, X_test, y_test) -> dict:
    """Compute the standard classification metrics for a fitted model."""
    preds = model.predict(X_test)
    proba = (
        model.predict_proba(X_test)[:, 1]
        if hasattr(model, "predict_proba")
        else preds.astype(float)
    )
    fpr, tpr, _ = roc_curve(y_test, proba)
    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds, zero_division=0),
        "recall": recall_score(y_test, preds, zero_division=0),
        "f1": f1_score(y_test, preds, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "auc": auc(fpr, tpr)},
        "predictions": preds.tolist(),
        "probabilities": proba.tolist(),
    }


def _tune_best(name: str, X_train, y_train):
    """Run a small GridSearchCV pass on the chosen model family."""
    if name == "Logistic Regression":
        grid = {"C": [0.1, 1.0, 10.0]}
        base = LogisticRegression(max_iter=1000, solver="liblinear")
    elif name == "Random Forest":
        grid = {"n_estimators": [200], "max_depth": [None, 8]}
        base = RandomForestClassifier(random_state=42, n_jobs=-1)
    elif name == "XGBoost" and HAS_XGB:
        grid = {"max_depth": [3, 5], "learning_rate": [0.1]}
        base = XGBClassifier(
            n_estimators=200,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )
    else:
        return None

    search = GridSearchCV(base, grid, cv=2, n_jobs=-1, scoring="accuracy")
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def train_and_evaluate(csv_path: str, save: bool = True) -> dict:
    """Train all candidate models, tune the best one and persist it."""
    raw = load_data(csv_path)
    X, y, scaler, encoders = preprocess(raw, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    results = {}
    fitted = {}
    cv_scores = {}
    for name, model in _build_models().items():
        cv = cross_val_score(model, X_train, y_train, cv=3, n_jobs=-1, scoring="accuracy")
        cv_scores[name] = {"mean": float(cv.mean()), "std": float(cv.std())}
        model.fit(X_train, y_train)
        fitted[name] = model
        results[name] = evaluate_model(model, X_test, y_test)

    # Pick the highest accuracy model and tune it further
    best_name = max(results.keys(), key=lambda k: results[k]["accuracy"])
    tuned = _tune_best(best_name, X_train, y_train)
    if tuned is not None:
        best_model, best_params = tuned
        results[best_name + " (Tuned)"] = evaluate_model(best_model, X_test, y_test)
    else:
        best_model, best_params = fitted[best_name], {}

    # Feature importances (where the classifier exposes them)
    if hasattr(best_model, "feature_importances_"):
        importances = dict(zip(X.columns, best_model.feature_importances_.tolist()))
    elif hasattr(best_model, "coef_"):
        importances = dict(zip(X.columns, np.abs(best_model.coef_[0]).tolist()))
    else:
        importances = {}

    bundle = {
        "model": best_model,
        "all_models": fitted,
        "cv_scores": cv_scores,
        "scaler": scaler,
        "encoders": encoders,
        "best_name": best_name,
        "best_params": best_params,
        "feature_columns": list(X.columns),
        "results": results,
        "importances": importances,
        "test_index": X_test.index.tolist(),
    }

    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)

    return bundle


def load_bundle(path: str = MODEL_PATH) -> dict | None:
    """Load a previously trained model bundle, or return None if absent."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def predict_single(bundle: dict, payload: dict, model_name: str | None = None) -> dict:
    """Run a single-row prediction against a loaded model bundle."""
    from .preprocessing import preprocess_single

    X = preprocess_single(payload, bundle["scaler"], bundle["encoders"])
    if model_name and model_name in bundle.get("all_models", {}):
        model = bundle["all_models"][model_name]
    else:
        model = bundle["model"]
    pred = int(model.predict(X)[0])
    proba = (
        float(model.predict_proba(X)[0, 1])
        if hasattr(model, "predict_proba")
        else float(pred)
    )
    return {"prediction": pred, "probability": proba}


def predict_all_models(bundle: dict, payload: dict) -> dict:
    """Score a single payload across every trained model in the bundle."""
    from .preprocessing import preprocess_single

    X = preprocess_single(payload, bundle["scaler"], bundle["encoders"])
    out = {}
    for name, model in bundle.get("all_models", {}).items():
        pred = int(model.predict(X)[0])
        proba = (
            float(model.predict_proba(X)[0, 1])
            if hasattr(model, "predict_proba")
            else float(pred)
        )
        out[name] = {"prediction": pred, "probability": proba}
    return out


def feature_contributions(bundle: dict, payload: dict) -> dict:
    """Approximate the contribution of each feature via one-at-a-time perturbation.

    For every feature we flip it to its opposite (numeric -> mean, categorical
    -> next category) and measure how the survival probability changes. The
    absolute delta is used as a rough importance score for THIS passenger.
    """
    from .preprocessing import preprocess_single, FEATURE_COLS

    base_X = preprocess_single(payload, bundle["scaler"], bundle["encoders"])
    model = bundle["model"]
    if not hasattr(model, "predict_proba"):
        return {}
    base_p = float(model.predict_proba(base_X)[0, 1])

    contribs = {}
    for col in FEATURE_COLS:
        perturbed = base_X.copy()
        perturbed[col] = 0.0  # zero in scaled space == population mean
        new_p = float(model.predict_proba(perturbed)[0, 1])
        contribs[col] = base_p - new_p  # signed contribution
    return contribs
