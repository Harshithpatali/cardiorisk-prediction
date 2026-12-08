"""Leakage-aware sigmoid calibration audit for the Framingham 10-year CHD model.

Uses nested cross-validation on development data for the calibration decision.
The existing holdout is reported as a diagnostic only because it has already been
used in prior development runs. This script never writes to the live R2 model key.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "framingham_clean.parquet"
SOURCE = ROOT / "models" / "framingham_tuned_candidate.joblib"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
SEED = 2026


def calibration_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=int)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, 11)))
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p <= hi if hi == edges[-1] else p < hi)
        if mask.any():
            bins.append({
                "n": int(mask.sum()),
                "mean_probability": float(p[mask].mean()),
                "observed_rate": float(y[mask].mean()),
            })
    # Calibration intercept/slope: observed outcome regressed on logit(prediction).
    logits = np.log(p / (1 - p)).reshape(-1, 1)
    calibration_fit = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    calibration_fit.fit(logits, y)
    return {
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "calibration_intercept": float(calibration_fit.intercept_[0]),
        "calibration_slope": float(calibration_fit.coef_[0, 0]),
        "expected_calibration_error_10_quantile_bins": float(
            sum(item["n"] / len(y) * abs(item["mean_probability"] - item["observed_rate"]) for item in bins)
        ),
        "calibration_bins": bins,
    }


def export_calibrated_logistic(calibrated, feature_names: list[str], threshold: float) -> dict:
    """Flatten sklearn sigmoid calibration + logistic pipeline to Worker-compatible logistic JSON."""
    if len(calibrated.calibrated_classifiers_) != 1:
        raise RuntimeError("Expected ensemble=False to produce exactly one calibrated classifier.")
    fitted = calibrated.calibrated_classifiers_[0]
    estimator = getattr(fitted, "estimator", None) or getattr(fitted, "base_estimator", None)
    calibrators = getattr(fitted, "calibrators", None)
    if estimator is None or not calibrators:
        raise RuntimeError("Could not inspect fitted sigmoid calibrator; refusing to export.")
    calibrator = calibrators[0]
    if not hasattr(calibrator, "a_") or not hasattr(calibrator, "b_"):
        raise RuntimeError("Unexpected sklearn sigmoid calibrator API; refusing to export.")
    if not isinstance(estimator, Pipeline):
        raise TypeError("Only a scikit-learn Pipeline can be exported.")
    steps = dict(estimator.named_steps)
    imputer = steps.get("imputer")
    classifier = steps.get("model")
    if not isinstance(imputer, SimpleImputer) or not isinstance(classifier, LogisticRegression):
        raise TypeError("Only the current median-imputed logistic pipeline is Worker-exportable.")
    scaler = steps.get("scale")
    if scaler is not None and not isinstance(scaler, StandardScaler):
        raise TypeError("Unsupported scaler in calibrated logistic pipeline.")

    # sklearn's sigmoid calibrator is expit(-(a * decision_score + b)).
    a = float(calibrator.a_)
    b = float(calibrator.b_)
    effective_coef = (-a * classifier.coef_[0]).astype(float)
    effective_intercept = float(-(a * classifier.intercept_[0] + b))
    payload = {
        "schema_version": 1,
        "model_name": "framingham_logistic_sigmoid_calibrated_candidate",
        "target": "TenYearCHD",
        "feature_names": feature_names,
        "imputer": {
            "statistics": [float(x) for x in imputer.statistics_],
            "indicator_features": [],
        },
        "threshold": float(threshold),
        "validation": (
            "Sigmoid calibration fitted using cross-validated development predictions; "
            "calibration decision assessed with nested stratified cross-validation. "
            "Not external or clinical validation."
        ),
        "disclaimer": (
            "Research-only estimate. Not a medical device, diagnosis, screening "
            "recommendation, or clinical decision tool."
        ),
        "kind": "logistic_regression",
        "coefficients": [effective_coef.tolist()],
        "intercept": [effective_intercept],
        "calibration": {"method": "sigmoid", "sklearn_a": a, "sklearn_b": b},
    }
    if scaler is not None:
        payload["scaler"] = {
            "mean": [float(x) for x in scaler.mean_],
            "scale": [float(x) if float(x) != 0 else 1.0 for x in scaler.scale_],
        }
    return payload


def worker_probability(row: pd.Series, payload: dict) -> float:
    values = []
    for i, name in enumerate(payload["feature_names"]):
        value = row[name]
        values.append(float(payload["imputer"]["statistics"][i]) if pd.isna(value) else float(value))
    if payload.get("scaler"):
        values = [
            (value - payload["scaler"]["mean"][i]) / payload["scaler"]["scale"][i]
            for i, value in enumerate(values)
        ]
    score = payload["intercept"][0] + sum(
        values[i] * payload["coefficients"][0][i] for i in range(len(values))
    )
    return float(expit(score))


def main() -> None:
    if not DATA.exists() or not SOURCE.exists():
        raise FileNotFoundError("Run Framingham notebooks 01–05 before this calibration audit.")
    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(DATA)
    artifact = joblib.load(SOURCE)
    target = artifact.get("target", "TenYearCHD")
    features = list(artifact["feature_names"])
    if target not in frame or not set(features).issubset(frame.columns):
        raise ValueError("Framingham data does not match the saved model schema.")
    X = frame[features].copy()
    y = frame[target].astype(int).to_numpy()
    if y.min() != 0 or y.max() != 1:
        raise ValueError("TenYearCHD must contain binary 0/1 labels.")

    # Match the documented historical split. It is not considered a pristine
    # external test set because previous project iterations have inspected it.
    from sklearn.model_selection import train_test_split
    X_dev, X_audit, y_dev, y_audit = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    base = artifact["model"]
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)

    uncalibrated_oof = cross_val_predict(
        clone(base), X_dev, y_dev, cv=outer, method="predict_proba", n_jobs=-1
    )[:, 1]
    nested_calibrator = CalibratedClassifierCV(
        estimator=clone(base), method="sigmoid", cv=inner, ensemble=False
    )
    calibrated_oof = cross_val_predict(
        nested_calibrator, X_dev, y_dev, cv=outer, method="predict_proba", n_jobs=-1
    )[:, 1]

    uncalibrated_cv = calibration_metrics(y_dev, uncalibrated_oof)
    calibrated_cv = calibration_metrics(y_dev, calibrated_oof)
    choose_calibrated = calibrated_cv["brier_score"] < uncalibrated_cv["brier_score"]

    report = {
        "dataset": "Framingham Heart Study public tabular cohort",
        "target": "TenYearCHD",
        "target_interpretation": "10-year coronary heart disease event; not heart attack alone.",
        "validation_note": (
            "Nested 5x5 stratified cross-validation on development partition is the primary "
            "calibration comparison. The historical random holdout has been inspected in "
            "prior iterations and is reported only as an audit diagnostic, not as a pristine "
            "independent validation set."
        ),
        "development_rows": int(len(X_dev)),
        "audit_holdout_rows": int(len(X_audit)),
        "nested_oof": {
            "uncalibrated": uncalibrated_cv,
            "sigmoid_calibrated": calibrated_cv,
        },
        "selection": {
            "rule": "Choose sigmoid calibration only if nested development OOF Brier score is lower.",
            "selected": "sigmoid_calibrated" if choose_calibrated else "uncalibrated",
            "calibration_improved_brier": bool(choose_calibrated),
        },
        "audit_holdout": {},
        "clinical_status": "Research/portfolio only; not clinically validated or approved.",
    }

    # Final diagnostic only. Do not use this already-inspected holdout to retune.
    if choose_calibrated:
        final_model = CalibratedClassifierCV(
            estimator=clone(base), method="sigmoid", cv=inner, ensemble=False
        )
        final_model.fit(X_dev, y_dev)
        p_audit = final_model.predict_proba(X_audit)[:, 1]
        report["audit_holdout"]["selected_model"] = calibration_metrics(y_audit, p_audit)
        report["audit_holdout"]["uncalibrated_reference"] = calibration_metrics(
            y_audit, base.fit(X_dev, y_dev).predict_proba(X_audit)[:, 1]
        )
        payload = export_calibrated_logistic(final_model, features, 0.5)
        worker_p = np.array([worker_probability(row, payload) for _, row in X_audit.iterrows()])
        parity_error = float(np.max(np.abs(worker_p - p_audit)))
        report["worker_export"] = {
            "candidate_created": True,
            "max_absolute_probability_difference": parity_error,
            "parity_passed": bool(parity_error <= 1e-10),
            "r2_live_key_modified": False,
        }
        if parity_error > 1e-10:
            raise RuntimeError(f"Worker export parity failed: max difference {parity_error}")
        (MODELS / "framingham_calibrated_candidate.json").write_text(
            json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8"
        )
        joblib.dump(final_model, MODELS / "framingham_calibrated_candidate.joblib", compress=3)
    else:
        base.fit(X_dev, y_dev)
        report["audit_holdout"]["selected_model"] = calibration_metrics(
            y_audit, base.predict_proba(X_audit)[:, 1]
        )
        report["worker_export"] = {
            "candidate_created": False,
            "reason": "Sigmoid calibration did not improve nested development OOF Brier score.",
            "r2_live_key_modified": False,
        }

    report["created_utc"] = pd.Timestamp.now(tz="UTC").isoformat()
    (REPORTS / "framingham_calibration_audit.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "selected": report["selection"]["selected"],
        "uncalibrated_nested_oof_brier": uncalibrated_cv["brier_score"],
        "calibrated_nested_oof_brier": calibrated_cv["brier_score"],
        "worker_export": report["worker_export"],
        "r2_live_key_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
