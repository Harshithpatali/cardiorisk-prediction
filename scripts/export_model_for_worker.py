"""Export the selected sklearn pipeline into a small JSON inference artifact for Workers."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "framingham_tuned_candidate.joblib"
OUTPUT = ROOT / "models" / "framingham_model.json"


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing tuned candidate: {SOURCE}")
    artifact = joblib.load(SOURCE)
    pipeline = artifact["model"]
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Expected a scikit-learn Pipeline.")
    steps = dict(pipeline.named_steps)
    imputer = steps["imputer"]
    classifier = steps["model"]
    features = artifact["feature_names"]
    indicator = getattr(imputer, "indicator_", None)
    indicator_features = [] if indicator is None else [int(x) for x in indicator.features_]
    payload = {
        "schema_version": 1,
        "model_name": artifact.get("selected_model", "framingham_tuned_candidate"),
        "target": artifact.get("target", "TenYearCHD"),
        "feature_names": features,
        "imputer": {
            "statistics": [float(x) for x in imputer.statistics_],
            "indicator_features": indicator_features,
        },
        "threshold": float(artifact.get("threshold", 0.5)),
        "validation": artifact.get("validation", "Development repeated stratified cross-validation; holdout evaluated once."),
        "disclaimer": "Research-only estimate. Not a medical device, diagnosis, screening recommendation, or clinical decision tool.",
    }
    scaler = steps.get("scale")
    if scaler is not None:
        payload["scaler"] = {
            "mean": [float(x) for x in scaler.mean_],
            "scale": [float(x) if float(x) != 0 else 1.0 for x in scaler.scale_],
        }

    if isinstance(classifier, LogisticRegression):
        payload.update({
            "kind": "logistic_regression",
            "coefficients": classifier.coef_.astype(float).tolist(),
            "intercept": classifier.intercept_.astype(float).tolist(),
        })
    elif isinstance(classifier, RandomForestClassifier):
        trees = []
        for estimator in classifier.estimators_:
            tree = estimator.tree_
            values = tree.value[:, 0, :]
            totals = values.sum(axis=1)
            positive = values[:, 1] / np.maximum(totals, 1e-15)
            trees.append({
                "children_left": tree.children_left.astype(int).tolist(),
                "children_right": tree.children_right.astype(int).tolist(),
                "feature": tree.feature.astype(int).tolist(),
                "threshold": tree.threshold.astype(float).tolist(),
                "positive_probability": positive.astype(float).tolist(),
            })
        payload.update({"kind": "random_forest", "trees": trees})
    else:
        raise TypeError(
            f"Selected model {type(classifier).__name__} is not yet supported by the Workers exporter. "
            "Do not deploy a different model as a substitute."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"Exported {payload['kind']} to {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
