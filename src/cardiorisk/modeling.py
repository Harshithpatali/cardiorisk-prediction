"""Leakage-aware baseline training and holdout evaluation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, confusion_matrix, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import TARGET, validate_framingham


def _make_pipeline(class_weight: str | None = "balanced") -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=3000, class_weight=class_weight, random_state=42)),
    ])


def _metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, Any]:
    pred = (probability >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "prevalence": float(np.mean(y_true)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "brier_score": float(brier_score_loss(y_true, probability)),
        "accuracy_at_0_5": float(accuracy_score(y_true, pred)),
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_true, pred)),
        "precision_at_0_5": float(precision_score(y_true, pred, zero_division=0)),
        "recall_at_0_5": float(recall_score(y_true, pred, zero_division=0)),
        "specificity_at_0_5": float(tn / (tn + fp)) if tn + fp else 0.0,
        "confusion_matrix_at_0_5": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_and_evaluate(
    frame: pd.DataFrame,
    output_dir: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Fit a logistic baseline using training-only CV and one untouched holdout."""
    validate_framingham(frame)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    y = frame[TARGET].astype(int)
    X = frame.drop(columns=[TARGET]).select_dtypes(include="number").copy()
    if X.shape[1] == 0:
        raise ValueError("No numeric predictors available.")
    if X.columns.duplicated().any():
        raise ValueError("Duplicate predictor names are not allowed.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    if y_train.value_counts().min() < 5:
        raise ValueError("Training split has fewer than five examples in a class.")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidate = _make_pipeline()
    cv_result = cross_validate(
        candidate, X_train, y_train, cv=cv,
        scoring={"roc_auc": "roc_auc", "average_precision": "average_precision",
                 "neg_brier": "neg_brier_score"},
        n_jobs=-1, error_score="raise",
    )
    baseline_result = cross_validate(
        DummyClassifier(strategy="prior"), X_train, y_train, cv=cv,
        scoring={"average_precision": "average_precision"}, n_jobs=-1, error_score="raise",
    )

    candidate.fit(X_train, y_train)
    probabilities = candidate.predict_proba(X_test)[:, 1]
    metrics = _metrics(y_test.to_numpy(), probabilities)
    model = {
        "model": candidate, "feature_names": X.columns.tolist(), "target": TARGET,
        "threshold": 0.5, "model_type": "logistic_regression_median_imputation_standard_scaling",
        "training_rows": int(len(X_train)), "holdout_rows": int(len(X_test)),
        "random_state": int(random_state),
    }
    joblib.dump(model, output / "framingham_model.joblib")

    report = {
        "project": "CardioRisk AI",
        "dataset": "Framingham Heart Study public tabular dataset",
        "target": TARGET,
        "feature_names": X.columns.tolist(),
        "feature_count": int(X.shape[1]),
        "split": {"test_size": test_size, "random_state": random_state,
                  "train_rows": int(len(X_train)), "holdout_rows": int(len(X_test))},
        "development_cv": {
            "folds": 5,
            "roc_auc_mean": float(np.mean(cv_result["test_roc_auc"])),
            "roc_auc_std": float(np.std(cv_result["test_roc_auc"])),
            "average_precision_mean": float(np.mean(cv_result["test_average_precision"])),
            "average_precision_std": float(np.std(cv_result["test_average_precision"])),
            "brier_score_mean": float(-np.mean(cv_result["test_neg_brier"])),
            "dummy_prior_average_precision_mean": float(np.mean(baseline_result["test_average_precision"])),
        },
        "holdout": metrics,
        "limitations": [
            "Research-only risk modelling; not a medical diagnosis or clinical decision tool.",
            "Random holdout validation is not temporal or external validation.",
            "The public dataset's population, collection period, and feature definitions limit transportability.",
            "Threshold 0.5 is a reporting default, not a clinically selected operating point.",
            "Calibration and decision-curve utility require separate assessment before clinical interpretation.",
        ],
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "MODEL_CARD.md").write_text(
        "# Framingham baseline model\n\nResearch-only logistic-regression baseline. "
        "Preprocessing is fitted inside the training pipeline. The holdout is excluded "
        "from cross-validation and used once for final reporting.\n\n"
        "This artifact is not a clinical device, diagnosis, or treatment recommendation. "
        "It has not been externally validated or approved for clinical use.\n",
        encoding="utf-8",
    )

    reloaded = joblib.load(output / "framingham_model.joblib")
    if reloaded["feature_names"] != X.columns.tolist():
        raise RuntimeError("Serialized feature schema does not match training schema.")
    round_trip = reloaded["model"].predict_proba(X_test)[:, 1]
    if not np.allclose(probabilities, round_trip, atol=1e-12, rtol=0):
        raise RuntimeError("Serialized model inference does not match in-memory inference.")
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise RuntimeError("Model produced invalid probabilities.")
    return report
