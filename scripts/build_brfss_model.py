"""Leakage-aware CDC BRFSS 2020 prevalence model benchmark and R2 publisher.

Uses the official _MICHD calculated outcome. This is a cross-sectional,
self-reported history classification target, not a future-risk estimate.
"""
from __future__ import annotations

import hashlib
import json
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pyreadstat
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "raw" / "brfss" / "LLCP2020.XPT"
OUT_DIR = ROOT / "data" / "processed" / "brfss_2020"
PARQUET_DIR = OUT_DIR / "parquet"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
CHUNK_ROWS = 100_000
SEED = 42

TARGET, WEIGHT, STRATA, PSU = "_MICHD", "_LLCPWT", "_STSTR", "_PSU"

# Target components CVDINFR4 and CVDCRHD4 are intentionally excluded.
FEATURE_CANDIDATES = [
    "_AGEG5YR", "SEXVAR", "_EDUCAG", "_INCOMG1",
    "GENHLTH", "_BMI5", "PHYSHLTH", "MENTHLTH",
    "_RFHYPE5", "_RFCHOL3", "_RFSMOK3", "_TOTINDA",
    "CVDSTRK3", "DIABETE4", "DIFFWALK", "HLTHPLN1", "_RFDRHV7",
    "MEDCOST", "CHOLCHK3", "CHECKUP1", "ASTHMA3",
]
NUMERIC_FEATURES = {"_BMI5", "PHYSHLTH", "MENTHLTH"}
INVALID_CODES = {
    "_AGEG5YR": [14, 77, 99], "SEXVAR": [7, 9, 77, 99],
    "_EDUCAG": [7, 9, 77, 99], "_INCOMG1": [7, 9, 77, 99],
    "GENHLTH": [7, 9, 77, 99], "_BMI5":[0,9999],
    "PHYSHLTH": [77, 99], "MENTHLTH": [77, 99],
    "_RFHYPE5": [7, 9, 77, 99], "_RFCHOL3": [7, 9, 77, 99],
    "_RFSMOK3": [7, 9, 77, 99], "_TOTINDA": [7, 9, 77, 99],
    "CVDSTRK3": [7, 9, 77, 99], "DIABETE4": [7, 9, 77, 99],
    "DIFFWALK": [7, 9, 77, 99], "HLTHPLN1": [7, 9, 77, 99], "_RFDRHV7": [7, 9, 77, 99],
    "MEDCOST": [7, 9, 77, 99], "CHOLCHK3": [7, 9, 77, 99],
    "CHECKUP1": [7, 9, 77, 99], "ASTHMA3": [7, 9, 77, 99],
}
CDC_DATA_URL = "https://www.cdc.gov/brfss/annual_data/annual_2020.html"
CDC_CODEBOOK_URL = "https://www.cdc.gov/brfss/annual_data/2020/pdf/codebook20_llcp-v2-508.pdf"


def ensure_dirs() -> None:
    for path in (PARQUET_DIR, REPORTS, MODELS):
        path.mkdir(parents=True, exist_ok=True)


def clean_feature(frame: pd.DataFrame, column: str) -> pd.Series:
    original = pd.to_numeric(frame[column], errors="coerce")
    values = original.mask(original.isin(INVALID_CODES.get(column, [])))
    if column in {"PHYSHLTH", "MENTHLTH"}:
        # CDC code 88 means zero days, not missing.
        values = values.mask(original.eq(88), 0)
    if column == "_BMI5":
        # CDC stores BMI with two implied decimal places.
        values = values / 100.0
    if column in NUMERIC_FEATURES:
        return values.astype("float32")
    return values.map(lambda value: str(int(value)) if pd.notna(value) else np.nan).astype(object)


def build_processed_dataset() -> dict:
    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Missing {SOURCE}. Download cardiorisk-ai/raw/brfss/LLCP2020.XPT from R2 first."
        )
    for old in PARQUET_DIR.glob("part-*.parquet"):
        old.unlink()

    offset = part = raw_rows = labelled_rows = positive_rows = negative_rows = 0
    positive_weight = total_weight = 0.0
    feature_names = None
    missing_counts: dict[str, int] = {}
    group_parts: list[np.ndarray] = []

    while True:
        frame, _meta = pyreadstat.read_xport(
            str(SOURCE), row_offset=offset, row_limit=CHUNK_ROWS
        )
        if frame.empty:
            break
        raw_rows += len(frame)
        if feature_names is None:
            required = {TARGET, WEIGHT, STRATA, PSU}
            missing_required = sorted(required.difference(frame.columns))
            if missing_required:
                raise KeyError(f"Missing required CDC fields: {missing_required}")
            feature_names = [c for c in FEATURE_CANDIDATES if c in frame.columns]
            absent = [c for c in FEATURE_CANDIDATES if c not in frame.columns]
            mandatory = {"_AGEG5YR", "SEXVAR", "GENHLTH", "_BMI5"}
            if not mandatory.issubset(feature_names) or len(feature_names) < 10:
                raise RuntimeError(
                    f"Incomplete predictor schema. Found={feature_names}; mandatory={sorted(mandatory)}"
                )
            missing_counts = {c: 0 for c in feature_names}
            print("Selected predictors:", feature_names)
            if absent:
                print("Optional predictors omitted:", absent)

        target = pd.to_numeric(frame[TARGET], errors="coerce").map({1: 1, 2: 0})
        weight = pd.to_numeric(frame[WEIGHT], errors="coerce")
        valid = target.notna() & weight.notna() & weight.gt(0)
        if valid.any():
            chunk = frame.loc[valid, feature_names].copy()
            for column in feature_names:
                chunk[column] = clean_feature(chunk, column)
                missing_counts[column] += int(chunk[column].isna().sum())

            strata = frame.loc[valid, STRATA].astype("string").fillna("NA")
            psu = frame.loc[valid, PSU].astype("string").fillna("NA")
            group_id = (strata + ":" + psu).map(
                lambda value: hashlib.sha256(value.encode()).hexdigest()[:20]
            )
            chunk["target"] = target.loc[valid].astype("int8").to_numpy()
            chunk["survey_weight"] = weight.loc[valid].astype("float64").to_numpy()
            chunk["split_group"] = group_id.astype("string").to_numpy()

            y_chunk = chunk["target"].to_numpy()
            w_chunk = chunk["survey_weight"].to_numpy()
            labelled_rows += len(chunk)
            positive_rows += int(y_chunk.sum())
            negative_rows += int((y_chunk == 0).sum())
            positive_weight += float(w_chunk[y_chunk == 1].sum())
            total_weight += float(w_chunk.sum())
            group_parts.append(chunk["split_group"].astype(str).to_numpy())

            pq.write_table(
                pa.Table.from_pandas(chunk, preserve_index=False),
                PARQUET_DIR / f"part-{part:05d}.parquet",
                compression="snappy",
            )
            print(
                f"Processed {len(chunk):,} records in part {part:05d}; "
                f"labelled total={labelled_rows:,}"
            )
            part += 1
        offset += len(frame)
        if len(frame) < CHUNK_ROWS:
            break

    if labelled_rows < 50_000 or positive_rows < 1_000:
        raise RuntimeError(
            f"Unexpected labelled cohort size: rows={labelled_rows}, positives={positive_rows}"
        )
    if feature_names is None or part == 0:
        raise RuntimeError("No BRFSS Parquet parts were produced.")

    modelling = ds.dataset(str(PARQUET_DIR), format="parquet").to_table().to_pandas()
    groups = np.concatenate(group_parts)
    y = modelling["target"].astype("int8").to_numpy()
    weights = modelling["survey_weight"].astype("float64").to_numpy()
    X = modelling[feature_names].copy()
    if len(groups) != len(X) or not np.isfinite(weights).all() or (weights <= 0).any():
        raise RuntimeError("Invalid weights or survey-group alignment in processed BRFSS data.")

    manifest = {
        "dataset": "CDC BRFSS 2020 LLCP combined landline and cellular file",
        "source_file": "LLCP2020.XPT",
        "source_r2_key": "cardiorisk-ai/raw/brfss/LLCP2020.XPT",
        "cdc_data_url": CDC_DATA_URL,
        "cdc_codebook_url": CDC_CODEBOOK_URL,
        "target_column": TARGET,
        "target_definition": (
            "CDC calculated _MICHD: 1 when CVDINFR4=1 OR CVDCRHD4=1; "
            "0 when both are 2. Missing, not-sure and refused responses are excluded."
        ),
        "raw_rows": int(raw_rows),
        "labelled_rows": int(labelled_rows),
        "positive_rows": int(positive_rows),
        "negative_rows": int(negative_rows),
        "unweighted_positive_prevalence": float(positive_rows / labelled_rows),
        "weighted_positive_prevalence": float(positive_weight / total_weight),
        "survey_weight_column": WEIGHT,
        "design_columns_used_for_group_split": [STRATA, PSU],
        "predictor_features": feature_names,
        "excluded_target_components": ["CVDINFR4", "CVDCRHD4"],
        "optional_predictors_omitted": [c for c in FEATURE_CANDIDATES if c not in feature_names],
        "missing_counts_after_label_filter": missing_counts,
        "missing_percent_after_label_filter": {
            c: float(missing_counts[c] / labelled_rows * 100) for c in feature_names
        },
        "processed_rows": int(len(modelling)),
        "parquet_parts": int(part),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope_warning": (
            "Cross-sectional self-reported prevalent CHD/MI classification; "
            "not incident disease prediction, not 10-year risk, and not a clinical tool."
        ),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pd.DataFrame(
        [
            {
                "feature": c,
                "missing_count": missing_counts[c],
                "missing_pct": missing_counts[c] / labelled_rows * 100,
            }
            for c in feature_names
        ]
    ).sort_values("missing_pct", ascending=False).to_csv(
        REPORTS / "brfss_2020_missingness.csv", index=False
    )
    return {"manifest": manifest, "X": X, "y": y, "weights": weights, "groups": groups}


def make_preprocessor(numeric_features: list[str], categorical_features: list[str], scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler(with_mean=False)))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=50, sparse_output=True)),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipe, numeric_features),
            ("categorical", categorical_pipe, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )


def weighted_metrics(y: np.ndarray, probability: np.ndarray, weight: np.ndarray, threshold: float) -> dict:
    prediction = probability >= threshold
    tp = float(weight[(y == 1) & prediction].sum())
    fp = float(weight[(y == 0) & prediction].sum())
    fn = float(weight[(y == 1) & ~prediction].sum())
    tn = float(weight[(y == 0) & ~prediction].sum())
    precision = tp / max(tp + fp, 1e-12)
    recall = tp / max(tp + fn, 1e-12)
    specificity = tn / max(tn + fp, 1e-12)
    f2 = 5 * precision * recall / max(4 * precision + recall, 1e-12)
    return {
        "roc_auc": float(roc_auc_score(y, probability, sample_weight=weight)),
        "average_precision": float(average_precision_score(y, probability, sample_weight=weight)),
        "brier_score": float(brier_score_loss(y, probability, sample_weight=weight)),
        "precision": float(precision),
        "recall_sensitivity": float(recall),
        "specificity": float(specificity),
        "f2": float(f2),
        "threshold": float(threshold),
        "weighted_prevalence": float(np.average(y, weights=weight)),
    }


def select_threshold(y: np.ndarray, probability: np.ndarray, weight: np.ndarray) -> tuple[float, dict]:
    best_threshold = 0.5
    best_metrics = None
    best_key = None
    for threshold in np.linspace(0.02, 0.80, 157):
        metrics = weighted_metrics(y, probability, weight, float(threshold))
        key = (metrics["f2"], metrics["precision"], float(threshold))
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(threshold)
            best_metrics = metrics
    assert best_metrics is not None
    return best_threshold, best_metrics


def train_and_compare(bundle: dict) -> dict:
    X, y = bundle["X"], bundle["y"]
    weights, groups = bundle["weights"], bundle["groups"]
    numeric_features = [c for c in X.columns if c in NUMERIC_FEATURES]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    dev_idx, test_idx = next(outer.split(X, y, groups))
    inner = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED + 1)
    train_rel, valid_rel = next(inner.split(X.iloc[dev_idx], y[dev_idx], groups[dev_idx]))
    train_idx, valid_idx = dev_idx[train_rel], dev_idx[valid_rel]

    if set(groups[train_idx]).intersection(groups[valid_idx]):
        raise RuntimeError("Train/validation split contains overlapping design groups.")
    if set(groups[train_idx]).intersection(groups[test_idx]) or set(groups[valid_idx]).intersection(groups[test_idx]):
        raise RuntimeError("Holdout split contains overlapping design groups.")

    models = {
        "logistic_regression": (
            make_preprocessor(numeric_features, categorical_features, True),
            LogisticRegression(C=0.5, max_iter=500, solver="lbfgs"),
        ),
        "lightgbm": (
            make_preprocessor(numeric_features, categorical_features, False),
            LGBMClassifier(
                objective="binary", n_estimators=300, learning_rate=0.04,
                num_leaves=15, min_child_samples=200, max_bin=127,
                subsample=0.85, colsample_bytree=0.85, reg_lambda=4.0,
                random_state=SEED, n_jobs=-1, verbosity=-1,
            ),
        ),
    }

    results = {}
    for name, (preprocessor, estimator) in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        fit_weight = weights[train_idx] / float(np.mean(weights[train_idx]))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X.iloc[train_idx], y[train_idx], model__sample_weight=fit_weight)
        for warning in caught[:5]:
            print(f"Training warning ({name}): {warning.message}")

        valid_probability = pipeline.predict_proba(X.iloc[valid_idx])[:, 1]
        threshold, valid_metrics = select_threshold(
            y[valid_idx], valid_probability, weights[valid_idx]
        )
        test_probability = pipeline.predict_proba(X.iloc[test_idx])[:, 1]
        test_metrics = weighted_metrics(
            y[test_idx], test_probability, weights[test_idx], threshold
        )
        test_at_05 = weighted_metrics(y[test_idx], test_probability, weights[test_idx], 0.5)
        results[name] = {
            "validation": valid_metrics,
            "test": test_metrics,
            "test_at_0_5": test_at_05,
            "selected_threshold": threshold,
        }
        joblib.dump(
            {
                "pipeline": pipeline,
                "feature_names": list(X.columns),
                "target": TARGET,
                "target_definition": bundle["manifest"]["target_definition"],
                "survey_weight_column": WEIGHT,
                "threshold": threshold,
                "validation_metrics": valid_metrics,
                "test_metrics": test_metrics,
                "research_only": True,
            },
            MODELS / f"brfss_2020_{name}.joblib",
            compress=3,
        )
        print(
            f"{name}: validation weighted AP={valid_metrics['average_precision']:.5f}; "
            f"test weighted AP={test_metrics['average_precision']:.5f}; "
            f"test weighted Brier={test_metrics['brier_score']:.5f}"
        )

    # Select using validation only; test data is held back for final reporting.
    winner = sorted(
        results,
        key=lambda name: (
            results[name]["validation"]["average_precision"],
            -results[name]["validation"]["brier_score"],
        ),
        reverse=True,
    )[0]
    summary = {
        "dataset": "CDC BRFSS 2020",
        "target": TARGET,
        "target_definition": bundle["manifest"]["target_definition"],
        "validation_strategy": (
            "StratifiedGroupKFold: 20% final holdout; remaining 80% split into "
            "64% train and 16% validation. Grouped by hashed _STSTR + _PSU."
        ),
        "selection_rule": (
            "Highest survey-weighted validation average precision; weighted Brier "
            "score breaks ties. Test metrics are not used for model selection."
        ),
        "split_sizes": {
            "train": int(len(train_idx)),
            "validation": int(len(valid_idx)),
            "test": int(len(test_idx)),
        },
        "selected_brfss_candidate": winner,
        "candidates": results,
        "feature_names": list(X.columns),
        "excluded_target_components": ["CVDINFR4", "CVDCRHD4"],
        "warning": (
            "Cross-sectional self-reported prevalent heart disease classification. "
            "Not incident disease prediction and not a replacement for Framingham."
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (REPORTS / "brfss_2020_model_comparison.json").write_text(json.dumps(summary, indent=2))
    rows = []
    for name, candidate in results.items():
        rows.append(
            {
                "model": name,
                "validation_weighted_average_precision": candidate["validation"]["average_precision"],
                "validation_weighted_brier": candidate["validation"]["brier_score"],
                "validation_weighted_roc_auc": candidate["validation"]["roc_auc"],
                "test_weighted_average_precision": candidate["test"]["average_precision"],
                "test_weighted_brier": candidate["test"]["brier_score"],
                "test_weighted_roc_auc": candidate["test"]["roc_auc"],
                "test_weighted_recall": candidate["test"]["recall_sensitivity"],
                "validation_selected_threshold": candidate["selected_threshold"],
                "selected": name == winner,
            }
        )
    pd.DataFrame(rows).to_csv(REPORTS / "brfss_2020_model_comparison.csv", index=False)
    (MODELS / "brfss_2020_selected_candidate.json").write_text(
        json.dumps(
            {
                "selected_model": winner,
                "selection_basis": summary["selection_rule"],
                "validation_metrics": results[winner]["validation"],
                "test_metrics": results[winner]["test"],
                "feature_names": list(X.columns),
                "target": TARGET,
                "research_only": True,
            },
            indent=2,
        )
    )
    return summary


def write_cross_track_report(summary: dict) -> Path:
    framingham_path = REPORTS / "tuned_model_holdout_metrics.json"
    framingham = None
    if framingham_path.exists():
        try:
            framingham = json.loads(framingham_path.read_text())
        except json.JSONDecodeError:
            framingham = None

    lines = [
        "# CardioRisk model-selection report",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Decision summary",
        "",
        "BRFSS and Framingham are separate modelling tracks with incompatible target definitions. "
        "They must not be ranked as if they estimate the same outcome or share comparable probabilities.",
        "",
        "## Framingham 10-year CHD track",
        "",
    ]
    if framingham:
        def fmt(key: str) -> str:
            value = framingham.get(key)
            return "not available" if value is None else f"{float(value):.5f}"
        lines.extend(
            [
                f"- Selected candidate: {framingham.get('selected_model', 'not recorded')}",
                f"- Holdout ROC-AUC: {fmt('roc_auc')}",
                f"- Holdout average precision: {fmt('average_precision')}",
                f"- Holdout Brier score: {fmt('brier_score')}",
                "- Target: TenYearCHD, a 10-year CHD event in the Framingham cohort.",
            ]
        )
    else:
        lines.append("Framingham holdout metrics were not produced in this workflow run.")

    winner = summary["selected_brfss_candidate"]
    candidate = summary["candidates"][winner]
    lines.extend(
        [
            "",
            "## BRFSS 2020 prevalent CHD/MI track",
            "",
            f"- Selected BRFSS candidate (validation-only selection): {winner}",
            f"- Labelled records: {sum(summary['split_sizes'].values()):,}",
            f"- Validation weighted average precision: {candidate['validation']['average_precision']:.5f}",
            f"- Test weighted average precision: {candidate['test']['average_precision']:.5f}",
            f"- Test weighted Brier score: {candidate['test']['brier_score']:.5f}",
            f"- Test weighted ROC-AUC: {candidate['test']['roc_auc']:.5f}",
            "- Target: _MICHD, self-reported history of myocardial infarction or coronary heart disease.",
            "- CVDINFR4 and CVDCRHD4, which define _MICHD, are excluded from the predictors.",
            "- Final survey weights _LLCPWT are used for model fitting and weighted evaluation.",
            "",
            "## Model-selection rule",
            "",
            "Within each dataset, candidate selection uses validation weighted average precision; "
            "weighted Brier score breaks ties. The final test split is not used for selection. "
            "Recall/sensitivity, specificity, F2, ROC-AUC and Brier are reported alongside AP.",
            "",
            "## Product decision",
            "",
            "Do not replace the existing Framingham model with the BRFSS candidate. Framingham "
            "estimates a 10-year CHD event; BRFSS classifies self-reported existing disease in a "
            "different cross-sectional survey. Replacement would change the target, features, "
            "inputs and interpretation. Keep the current app on the Framingham track unless a "
            "separate product redesign and validation is approved.",
            "",
            "## Dataset inventory",
            "",
            "| Dataset | Raw data in R2 | Modelling status |",
            "|---|---|---|",
            "| Framingham | raw/framingham/framingham.csv | Existing 10-year CHD benchmark |",
            "| UCI Heart Disease | raw/uci/heart+disease.zip | Uploaded/profiled; separate model not trained here |",
            "| CDC BRFSS 2020 | raw/brfss/LLCP2020.XPT | Processed and modelled in this workflow |",
            "",
            "## Limitations",
            "",
            "- BRFSS is cross-sectional and based on self-reported diagnosis; it cannot establish future disease incidence.",
            "- Survey weights are used for fitting and weighted point metrics. This workflow does not estimate design-based standard errors or confidence intervals.",
            "- Portfolio/research use only. Not medical diagnosis, screening advice, treatment guidance or a clinical decision tool.",
            "",
            "## Official source",
            "",
            f"- CDC 2020 survey documentation: {CDC_DATA_URL}",
            f"- CDC 2020 codebook: {CDC_CODEBOOK_URL}",
        ]
    )
    path = REPORTS / "cardiorisk_model_selection_report.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def publish_to_r2() -> None:
    required = ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise RuntimeError("Missing R2 GitHub Actions secrets: " + ", ".join(missing))
    import boto3

    client = boto3.client(
        "s3",
        endpoint_url=f"https://{os.environ['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )
    bucket = os.environ["R2_BUCKET"]
    prefix = os.getenv("R2_PREFIX", "cardiorisk-ai").strip("/")
    upload_roots = [
        # Publish every processed dataset artifact (including Framingham outputs
        # created earlier in the same run), preserving its local directory tree.
        (ROOT / "data" / "processed", f"{prefix}/processed"),
        (REPORTS, f"{prefix}/reports/brfss_2020"),
        (MODELS, f"{prefix}/models/brfss_2020"),
    ]
    uploaded: set[Path] = set()
    for local_root, remote_prefix in upload_roots:
        for path in local_root.rglob("*"):
            if not path.is_file() or path in uploaded:
                continue
            if local_root == REPORTS and not (
                path.name.startswith("brfss_2020")
                or path.name == "cardiorisk_model_selection_report.md"
            ):
                continue
            if local_root == MODELS and not path.name.startswith("brfss_2020"):
                continue
            relative = path.relative_to(local_root)
            key = f"{remote_prefix}/{relative.as_posix()}"
            content_type = (
                "application/vnd.apache.parquet" if path.suffix == ".parquet"
                else "application/json" if path.suffix == ".json"
                else "text/markdown" if path.suffix == ".md"
                else "text/csv" if path.suffix == ".csv"
                else "application/octet-stream"
            )
            client.upload_file(str(path), bucket, key, ExtraArgs={"ContentType": content_type})
            uploaded.add(path)
            print(f"Published {path} -> s3://{bucket}/{key}")
    if not uploaded:
        raise RuntimeError("No BRFSS processed/model artifacts were uploaded to R2.")


def main() -> None:
    ensure_dirs()
    bundle = build_processed_dataset()
    summary = train_and_compare(bundle)
    report_path = write_cross_track_report(summary)
    print(f"Model-selection report written: {report_path}")
    publish_to_r2()
    print("BRFSS 2020 processing, model benchmark, report and R2 upload completed.")


if __name__ == "__main__":
    main()
