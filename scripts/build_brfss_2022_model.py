"""Build the BRFSS 2022 historical heart-attack classification track.

Source: official CDC BRFSS 2022 combined landline/cellular XPT.
Target: CVDINFR4 (self-reported ever had a heart attack/MI).
CVDCRHD4 (angina/CHD) is deliberately excluded from both target and predictors.
This is cross-sectional history classification, not future-event prediction.
"""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyreadstat
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "brfss_2022"
PROCESSED_DIR = ROOT / "data" / "processed" / "brfss_2022"
REPORT_DIR = ROOT / "reports" / "brfss_2022"
MODEL_DIR = ROOT / "models" / "brfss_2022"
SOURCE_URL = "https://www.cdc.gov/brfss/annual_data/2022/files/LLCP2022XPT.zip"
SOURCE_ZIP = RAW_DIR / "LLCP2022XPT.zip"
SOURCE_XPT = RAW_DIR / "LLCP2022.XPT"

TARGET_SOURCE = "CVDINFR4"
TARGET = "HadHeartAttack"
NUMERIC_FEATURES = ["_AGEG5YR", "PHYSHLTH", "MENTHLTH", "BMI", "SLEPTIM1"]
CATEGORICAL_FEATURES = [
    "SEXVAR", "GENHLTH", "_RFSMOK3", "EXERANY2", "CVDSTRK3", "DIABETE4",
    "DIFFWALK", "ASTHMA3", "CHCKDNY2", "HAVARTH4", "ADDEPEV3",
]
WEIGHT = "_LLCPWT"
STRATA = "_STSTR"
PSU = "_PSU"
SEED = 2026

BINARY_LABELS = {
    "EXERANY2": {1: "Yes", 2: "No"},
    "CVDSTRK3": {1: "Yes", 2: "No"},
    "DIFFWALK": {1: "Yes", 2: "No"},
    "ASTHMA3": {1: "Yes", 2: "No"},
    "CHCKDNY2": {1: "Yes", 2: "No"},
    "HAVARTH4": {1: "Yes", 2: "No"},
    "ADDEPEV3": {1: "Yes", 2: "No"},
    "_RFSMOK3": {1: "No", 2: "Yes"},
}
CATEGORY_LABELS = {
    "SEXVAR": {1: "Male", 2: "Female"},
    "GENHLTH": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
    "DIABETE4": {
        1: "Yes", 2: "Yes, during pregnancy only", 3: "No",
        4: "No, borderline or prediabetes",
    },
}


def download_source() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE_ZIP.exists():
        from urllib.request import urlopen
        with urlopen(SOURCE_URL, timeout=180) as response, SOURCE_ZIP.open("wb") as out:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    if not SOURCE_XPT.exists():
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            members = archive.namelist()
            match = next((m for m in members if m.strip().upper().endswith("LLCP2022.XPT")), None)
            if match is None:
                raise RuntimeError(f"CDC archive did not contain LLCP2022.XPT: {members}")
            with archive.open(match) as source, SOURCE_XPT.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)


def prepare_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    required = [
        TARGET_SOURCE, *NUMERIC_FEATURES, *CATEGORICAL_FEATURES,
        WEIGHT, STRATA, PSU,
    ]
    # BMI is derived from the CDC hundredths-scaled _BMI5 variable.
    source_required = [c for c in required if c != "BMI"] + ["_BMI5"]
    missing = sorted(set(source_required) - set(raw.columns))
    if missing:
        raise ValueError(f"Required CDC 2022 variables are absent: {missing}")

    frame = raw[source_required].copy()
    frame[TARGET] = pd.to_numeric(frame[TARGET_SOURCE], errors="coerce").map({1: 1, 2: 0})
    frame["BMI"] = pd.to_numeric(frame["_BMI5"], errors="coerce") / 100.0
    frame.loc[pd.to_numeric(frame["_BMI5"], errors="coerce").isin([0, 9999]), "BMI"] = np.nan
    frame.drop(columns=[TARGET_SOURCE, "_BMI5"], inplace=True)

    for col in ["PHYSHLTH", "MENTHLTH"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").replace({88: 0, 77: np.nan, 99: np.nan})
    frame["SLEPTIM1"] = pd.to_numeric(frame["SLEPTIM1"], errors="coerce").replace({0: np.nan, 77: np.nan, 99: np.nan})
    frame["_AGEG5YR"] = pd.to_numeric(frame["_AGEG5YR"], errors="coerce")
    frame["BMI"] = pd.to_numeric(frame["BMI"], errors="coerce").where(frame["BMI"].between(10, 80))

    for col, labels in CATEGORY_LABELS.items():
        values = pd.to_numeric(frame[col], errors="coerce")
        frame[col] = values.map(labels)
    for col, labels in BINARY_LABELS.items():
        values = pd.to_numeric(frame[col], errors="coerce")
        frame[col] = values.map(labels)
    for col in CATEGORICAL_FEATURES:
        if col not in CATEGORY_LABELS and col not in BINARY_LABELS:
            frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("Int64").astype("string")
        else:
            frame[col] = frame[col].astype("string")

    frame[WEIGHT] = pd.to_numeric(frame[WEIGHT], errors="coerce")
    frame[STRATA] = pd.to_numeric(frame[STRATA], errors="coerce")
    frame[PSU] = pd.to_numeric(frame[PSU], errors="coerce")
    frame = frame.dropna(subset=[TARGET, WEIGHT, STRATA, PSU])
    frame = frame.loc[frame[WEIGHT] > 0].copy()
    frame[TARGET] = frame[TARGET].astype("int8")
    frame["__group"] = frame[STRATA].astype("int64").astype(str) + "_" + frame[PSU].astype("int64").astype(str)

    quality = {
        "raw_rows": int(len(raw)),
        "labelled_rows": int(len(frame)),
        "positive_rows": int(frame[TARGET].sum()),
        "negative_rows": int((frame[TARGET] == 0).sum()),
        "unweighted_positive_prevalence": float(frame[TARGET].mean()),
        "weighted_positive_prevalence": float(np.average(frame[TARGET], weights=frame[WEIGHT])),
        "missingness": {
            c: {"count": int(frame[c].isna().sum()), "pct": float(frame[c].isna().mean() * 100)}
            for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES
        },
        "feature_names": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "target_definition": "CVDINFR4=1 (ever told had a heart attack/MI); CVDINFR4=2 (no). Unknown/refused responses excluded.",
        "excluded_variables": ["CVDCRHD4", "HadAngina", "_LLCPWT", "_STSTR", "_PSU"],
        "scope_warning": "Cross-sectional, self-reported historical heart-attack classification. Not future-event prediction or a clinical risk score.",
    }
    return frame, quality


def make_pipeline(model):
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=100)),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES),
    ], sparse_threshold=1.0)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def weighted_metrics(y, p, w, threshold=0.5):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    w = np.asarray(w, dtype=float)
    pred = p >= threshold
    tp = float(w[(y == 1) & pred].sum())
    fp = float(w[(y == 0) & pred].sum())
    fn = float(w[(y == 1) & ~pred].sum())
    tn = float(w[(y == 0) & ~pred].sum())
    precision = tp / max(tp + fp, 1e-12)
    recall = tp / max(tp + fn, 1e-12)
    specificity = tn / max(tn + fp, 1e-12)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-12)
    return {
        "roc_auc": float(roc_auc_score(y, p, sample_weight=w)),
        "average_precision": float(average_precision_score(y, p, sample_weight=w)),
        "brier_score": float(brier_score_loss(y, p, sample_weight=w)),
        "precision": precision, "recall_sensitivity": recall,
        "specificity": specificity, "f2": float(f2),
        "weighted_prevalence": float(np.average(y, weights=w)),
        "threshold": float(threshold),
    }


def choose_threshold(y, p, w):
    best = None
    for threshold in np.linspace(0.02, 0.80, 157):
        metrics = weighted_metrics(y, p, w, float(threshold))
        key = (metrics["f2"], metrics["precision"], float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold), metrics)
    return best[1], best[2]


def fit_calibrator(y, p, w):
    scores = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    calibrator.fit(scores, y, sample_weight=w / np.mean(w))
    return calibrator


def calibrated_probability(calibrator, p):
    scores = logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return expit(calibrator.coef_[0, 0] * scores[:, 0] + calibrator.intercept_[0])


def feature_schema(categories):
    schema = [
        {"name": "_AGEG5YR", "label": "Age category (CDC code)", "type": "number", "min": 1, "max": 14, "step": 1},
        {"name": "PHYSHLTH", "label": "Physical health: days not good in past 30 days", "type": "number", "min": 0, "max": 30, "step": 1},
        {"name": "MENTHLTH", "label": "Mental health: days not good in past 30 days", "type": "number", "min": 0, "max": 30, "step": 1},
        {"name": "BMI", "label": "Body mass index (kg/m²)", "type": "number", "min": 10, "max": 80, "step": 0.1},
        {"name": "SLEPTIM1", "label": "Sleep hours in a 24-hour period", "type": "number", "min": 1, "max": 24, "step": 1},
    ]
    labels = {
        "SEXVAR": {"Male": "Male", "Female": "Female"},
        "GENHLTH": {"Excellent": "Excellent", "Very good": "Very good", "Good": "Good", "Fair": "Fair", "Poor": "Poor"},
        "_RFSMOK3": {"No": "Not currently smoking", "Yes": "Currently smoking"},
        "DIABETE4": {
            "Yes": "Diabetes", "Yes, during pregnancy only": "Pregnancy-related diabetes only",
            "No": "No diabetes", "No, borderline or prediabetes": "Borderline/prediabetes",
        },
    }
    for col in CATEGORICAL_FEATURES:
        opts = [{"value": str(v), "label": labels.get(col, {}).get(str(v), str(v))}
                for v in categories[col]]
        schema.append({"name": col, "label": col.replace("_", "").replace("VAR", " (sex)").replace("GENHLTH", "General health").replace("RFSMOK3", "Current smoking").replace("EXERANY2", "Physical activity").replace("CVDSTRK3", "Previous stroke").replace("DIABETE4", "Diabetes status").replace("DIFFWALK", "Difficulty walking").replace("ASTHMA3", "Asthma").replace("CHCKDNY2", "Kidney disease").replace("HAVARTH4", "Arthritis").replace("ADDEPEV3", "Depressive disorder"), "type": "categorical", "options": opts})
    return schema


def export_worker_model(pipeline, calibrator, threshold, validation, winner):
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    num_pipe = pre.named_transformers_["numeric"]
    cat_pipe = pre.named_transformers_["categorical"]
    numeric_imputer = dict(zip(NUMERIC_FEATURES, [float(v) for v in num_pipe.named_steps["imputer"].statistics_]))
    scaler = num_pipe.named_steps["scaler"]
    numeric_scaler = {
        "mean": dict(zip(NUMERIC_FEATURES, [float(v) for v in scaler.mean_])),
        "scale": dict(zip(NUMERIC_FEATURES, [float(v) if float(v) != 0 else 1.0 for v in scaler.scale_])),
    }
    cat_imputer = dict(zip(CATEGORICAL_FEATURES, [str(v) for v in cat_pipe.named_steps["imputer"].statistics_]))
    ohe = cat_pipe.named_steps["onehot"]
    categories = {name: [str(v) for v in values] for name, values in zip(CATEGORICAL_FEATURES, ohe.categories_)}
    slope = float(calibrator.coef_[0, 0])
    intercept = float(calibrator.intercept_[0])
    payload = {
        "schema_version": 1,
        "model_name": f"brfss_2022_{winner}_sigmoid_calibrated",
        "target": "HadHeartAttack",
        "kind": "brfss_logistic_regression" if isinstance(model, LogisticRegression) else "brfss_lightgbm",
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_imputer": numeric_imputer,
        "numeric_scaler": numeric_scaler,
        "categorical_imputer": cat_imputer,
        "categories": categories,
        "feature_schema": feature_schema(categories),
        "calibration": {"method": "weighted_platt_scaling", "slope": slope, "intercept": intercept},
        "threshold": float(threshold),
        "validation": validation,
        "disclaimer": "Research-only historical classification. Not future cardiovascular risk, diagnosis, screening advice, or clinical decision support.",
    }
    if isinstance(model, LogisticRegression):
        payload["coefficients"] = (slope * model.coef_[0]).astype(float).tolist()
        payload["intercept"] = [float(slope * model.intercept_[0] + intercept)]
        payload["kind"] = "brfss_logistic_regression"
        # Combined calibrated logistic score; no additional calibrator step is needed in Worker.
        payload["calibration"] = {"method": "folded_into_logistic_coefficients"}
    else:
        dump = model.booster_.dump_model()
        if dump.get("objective", "").split()[0] != "binary":
            raise RuntimeError(f"Unexpected LightGBM objective: {dump.get('objective')}")
        payload["trees"] = [item["tree_structure"] for item in dump["tree_info"]]
        payload["calibration"] = {"method": "weighted_platt_scaling", "slope": slope, "intercept": intercept}
    return payload


def worker_predict(row, payload):
    values = []
    for name in payload["numeric_features"]:
        value = row[name]
        value = payload["numeric_imputer"][name] if pd.isna(value) else float(value)
        values.append((value - payload["numeric_scaler"]["mean"][name]) / payload["numeric_scaler"]["scale"][name])
    for name in payload["categorical_features"]:
        value = payload["categorical_imputer"][name] if pd.isna(row[name]) else str(row[name])
        values.extend([1.0 if value == category else 0.0 for category in payload["categories"][name]])
    if payload["kind"] == "brfss_logistic_regression":
        score = payload["intercept"][0] + sum(a * b for a, b in zip(payload["coefficients"], values))
        return float(expit(score))
    score = 0.0
    def leaf(node):
        nonlocal score
        while "leaf_value" not in node:
            idx = int(node["split_feature"])
            value = values[idx]
            threshold = float(node["threshold"])
            left = value <= threshold if node.get("decision_type", "<=") == "<=" else value == threshold
            node = node["left_child"] if left else node["right_child"]
        score += float(node["leaf_value"])
    for tree in payload["trees"]:
        leaf(tree)
    return float(expit(float(payload["calibration"]["slope"]) * score + float(payload["calibration"]["intercept"])))


def upload_r2():
    required = ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing R2 GitHub Actions secrets: " + ", ".join(missing))
    import boto3
    client = boto3.client(
        "s3", endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"], region_name="auto",
    )
    bucket = os.environ["R2_BUCKET"]
    prefix = "cardiorisk-ai"
    files = [
        (SOURCE_ZIP, f"{prefix}/raw/brfss_2022/LLCP2022XPT.zip", "application/zip"),
        (PROCESSED_DIR / "brfss_2022_curated.parquet", f"{prefix}/processed/brfss_2022/brfss_2022_curated.parquet", "application/vnd.apache.parquet"),
        (PROCESSED_DIR / "manifest.json", f"{prefix}/processed/brfss_2022/manifest.json", "application/json"),
        (REPORT_DIR / "model_comparison.json", f"{prefix}/reports/brfss_2022/model_comparison.json", "application/json"),
        (REPORT_DIR / "model_comparison.csv", f"{prefix}/reports/brfss_2022/model_comparison.csv", "text/csv"),
        (MODEL_DIR / "selected_model.joblib", f"{prefix}/models/brfss_2022/selected_model.joblib", "application/octet-stream"),
        (MODEL_DIR / "brfss_2022_model.json", f"{prefix}/models/brfss_2022/brfss_2022_model.json", "application/json"),
    ]
    for local, key, content_type in files:
        if local.exists():
            client.upload_file(str(local), bucket, key, ExtraArgs={"ContentType": content_type})
            print(f"Uploaded s3://{bucket}/{key}")


def main():
    for path in (RAW_DIR, PROCESSED_DIR, REPORT_DIR, MODEL_DIR):
        path.mkdir(parents=True, exist_ok=True)
    download_source()
    needed = sorted(set([
        TARGET_SOURCE, "_BMI5", *NUMERIC_FEATURES, *CATEGORICAL_FEATURES,
        WEIGHT, STRATA, PSU,
    ]) - {"BMI"})
    raw, meta = pyreadstat.read_xport(str(SOURCE_XPT), usecols=needed)
    frame, quality = prepare_frame(raw)
    frame.to_parquet(PROCESSED_DIR / "brfss_2022_curated.parquet", index=False)
    X = frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES].copy()
    y = frame[TARGET].to_numpy(dtype=int)
    weights = frame[WEIGHT].to_numpy(dtype=float)
    groups = frame["__group"].to_numpy()

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
    train_rel, temp_rel = next(inner.split(X.iloc[dev_idx], y[dev_idx], groups[dev_idx]))
    train_idx, temp_idx = dev_idx[train_rel], dev_idx[temp_rel]
    cal_split = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED + 2)
    cal_rel, valid_rel = next(cal_split.split(X.iloc[temp_idx], y[temp_idx], groups[temp_idx]))
    cal_idx, valid_idx = temp_idx[cal_rel], temp_idx[valid_rel]

    group_sets = [set(groups[idx]) for idx in (train_idx, cal_idx, valid_idx, test_idx)]
    for i in range(len(group_sets)):
        for j in range(i + 1, len(group_sets)):
            if group_sets[i].intersection(group_sets[j]):
                raise RuntimeError("Survey strata/PSU groups overlap across data partitions.")

    candidates = {
        "logistic_regression": LogisticRegression(max_iter=1500, solver="lbfgs", C=0.5),
        "lightgbm": LGBMClassifier(
            objective="binary", n_estimators=350, learning_rate=0.04,
            num_leaves=15, min_child_samples=200, reg_lambda=5.0,
            colsample_bytree=0.85, subsample=0.85, subsample_freq=1,
            random_state=SEED, n_jobs=-1, verbosity=-1,
        ),
    }
    results = {}
    fitted = {}
    for name, estimator in candidates.items():
        print(f"Training BRFSS 2022 {name}...", flush=True)
        pipeline = make_pipeline(estimator)
        w_train = weights[train_idx] / float(np.mean(weights[train_idx]))
        pipeline.fit(X.iloc[train_idx], y[train_idx], model__sample_weight=w_train)
        p_cal_raw = pipeline.predict_proba(X.iloc[cal_idx])[:, 1]
        calibrator = fit_calibrator(y[cal_idx], p_cal_raw, weights[cal_idx])
        p_valid = calibrated_probability(calibrator, pipeline.predict_proba(X.iloc[valid_idx])[:, 1])
        threshold, valid_metrics = choose_threshold(y[valid_idx], p_valid, weights[valid_idx])
        p_test = calibrated_probability(calibrator, pipeline.predict_proba(X.iloc[test_idx])[:, 1])
        test_metrics = weighted_metrics(y[test_idx], p_test, weights[test_idx], threshold)
        results[name] = {
            "validation": weighted_metrics(y[valid_idx], p_valid, weights[valid_idx], threshold),
            "test": test_metrics,
            "selected_threshold_from_validation": threshold,
        }
        fitted[name] = (pipeline, calibrator, threshold)
        joblib.dump({"pipeline": pipeline, "calibrator": calibrator, "target": TARGET, "feature_names": list(X.columns)}, MODEL_DIR / f"{name}.joblib", compress=3)
        print(f"{name}: validation AP={valid_metrics['average_precision']:.5f}, test AP={test_metrics['average_precision']:.5f}, test Brier={test_metrics['brier_score']:.5f}", flush=True)

    winner = sorted(results, key=lambda name: (results[name]["validation"]["average_precision"], -results[name]["validation"]["brier_score"]), reverse=True)[0]
    pipeline, calibrator, threshold = fitted[winner]
    payload = export_worker_model(
        pipeline, calibrator, threshold,
        "Survey-design group holdout; train/calibration/validation/test are disjoint by _STSTR + _PSU. Calibration fitted on separate calibration partition; threshold selected on validation only.",
        winner,
    )
    sample_idx = np.linspace(0, len(test_idx) - 1, min(250, len(test_idx)), dtype=int)
    parity = np.array([worker_predict(X.iloc[test_idx[i]], payload) for i in sample_idx])
    sklearn_p = calibrated_probability(calibrator, pipeline.predict_proba(X.iloc[test_idx[sample_idx]])[:, 1])
    max_error = float(np.max(np.abs(parity - sklearn_p)))
    if max_error > 1e-8:
        raise RuntimeError(f"Worker inference parity failed: max probability difference {max_error}")
    payload["worker_parity_max_abs_error"] = max_error
    payload["research_only"] = True
    (MODEL_DIR / "brfss_2022_model.json").write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    joblib.dump({"pipeline": pipeline, "calibrator": calibrator, "target": TARGET, "threshold": threshold, "research_only": True}, MODEL_DIR / "selected_model.joblib", compress=3)

    report = {
        "dataset": "CDC BRFSS 2022 combined landline and cellular survey",
        "source_url": SOURCE_URL,
        "target": TARGET,
        "target_definition": quality["target_definition"],
        "validation_design": "StratifiedGroupKFold; group = _STSTR + _PSU. Train, calibration, validation and test partitions are group-disjoint.",
        "split_rows": {"train": len(train_idx), "calibration": len(cal_idx), "validation": len(valid_idx), "test": len(test_idx)},
        "selected_model": winner,
        "candidates": results,
        "threshold_policy": "F2-maximizing threshold selected on validation partition only; not a clinical threshold.",
        "worker_parity": {"max_absolute_probability_error": max_error, "passed": max_error <= 1e-8},
        "quality": quality,
        "scope_warning": "Cross-sectional self-reported historical heart-attack classification. Not future-event prediction, not a 5/10-year risk score, and not a clinical tool.",
        "limitations": [
            "Risk-factor measurements may have been collected after a respondent's heart attack; temporal direction and causality cannot be inferred.",
            "Survey weights are used for fitting, calibration and weighted point metrics. Design-based confidence intervals are not estimated in this workflow.",
            "Performance is internal to one survey year and requires external/temporal validation before clinical interpretation.",
        ],
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    (REPORT_DIR / "model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame([{"model": name, **{f"validation_{k}": v for k, v in item["validation"].items()}, **{f"test_{k}": v for k, v in item["test"].items()}, "selected": name == winner} for name, item in results.items()]).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    (PROCESSED_DIR / "manifest.json").write_text(json.dumps({
        "source": "CDC BRFSS 2022 LLCP2022XPT.zip",
        "source_url": SOURCE_URL,
        "source_file": "LLCP2022.XPT",
        "target": TARGET,
        "feature_names": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
        "survey_weight": WEIGHT,
        "strata": STRATA,
        "psu": PSU,
        "quality": quality,
        "scope_warning": report["scope_warning"],
    }, indent=2), encoding="utf-8")
    print(json.dumps({"selected_model": winner, "test_metrics": results[winner]["test"], "worker_parity_max_abs_error": max_error}, indent=2))
    upload_r2()


if __name__ == "__main__":
    main()
