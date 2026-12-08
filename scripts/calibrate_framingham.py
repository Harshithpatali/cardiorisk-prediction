"""Single-source calibration decision audit for the Framingham nested OOF evaluation.

This script intentionally does not fit a second model, create a worker candidate,
or modify any R2 key. Calibration selection is read from the same full-cohort
nested OOF predictions/report produced by evaluate_framingham_nested.py.
"""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
COMPARISON = REPORTS / "framingham_nested_calibration_comparison.csv"
NESTED = REPORTS / "framingham_nested_evaluation.json"
OUTPUT = REPORTS / "framingham_calibration_audit.json"


def main():
    if not COMPARISON.exists() or not NESTED.exists():
        raise FileNotFoundError("Run scripts/evaluate_framingham_nested.py first.")
    table = pd.read_csv(COMPARISON)
    nested = json.loads(NESTED.read_text(encoding="utf-8"))
    target = "elasticnet"
    candidates = table[table["candidate"].str.startswith(target + "|")].copy()
    if candidates.empty:
        raise RuntimeError("Nested calibration table has no Elastic Net candidates.")
    candidates = candidates.sort_values(["brier", "log_loss", "roc_auc"], ascending=[True, True, False])
    selected = str(candidates.iloc[0]["candidate"]).split("|", 1)[1]
    uncal = candidates[candidates["candidate"] == target + "|uncalibrated"].iloc[0]
    sigmoid = candidates[candidates["candidate"] == target + "|sigmoid"].iloc[0]
    isotonic = candidates[candidates["candidate"] == target + "|isotonic"].iloc[0]
    report = {
        "dataset": nested.get("dataset"),
        "target": nested.get("target"),
        "n": nested.get("n"),
        "events": nested.get("events"),
        "prevalence": nested.get("prevalence"),
        "protocol": (
            "Single full-cohort 5-fold outer stratified OOF evaluation with 3-fold inner "
            "hyperparameter tuning. Calibration candidates are compared on the exact same "
            "outer-fold participants and labels. No separate 80/20 split is used for the "
            "calibration selection decision."
        ),
        "selection_rule": "Lowest pooled outer-OOF Brier; log-loss tie-break; ROC-AUC final tie-break.",
        "candidate_metrics": {
            "uncalibrated": uncal.to_dict(),
            "sigmoid": sigmoid.to_dict(),
            "isotonic": isotonic.to_dict(),
        },
        "selected_calibration": selected,
        "sigmoid_brier_delta_vs_uncalibrated": float(sigmoid["brier"] - uncal["brier"]),
        "isotonic_brier_delta_vs_uncalibrated": float(isotonic["brier"] - uncal["brier"]),
        "nested_best_model": nested.get("best_candidate"),
        "nested_best_metrics": nested.get("best_metrics"),
        "decision": (
            "Sigmoid selected by the common OOF Brier rule."
            if selected == "sigmoid" else
            "No calibration method beats the uncalibrated candidate under the common OOF Brier rule."
            if selected == "uncalibrated" else
            "Isotonic selected by the common OOF Brier rule."
        ),
        "worker_export": {
            "candidate_created": False,
            "reason": "Export is gated until threshold policy audit and compatible external validation are completed.",
            "r2_live_key_modified": False,
        },
        "clinical_status": "Research/portfolio only; not clinically validated or approved.",
    }
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "selected_calibration": selected,
        "uncalibrated_brier": float(uncal["brier"]),
        "sigmoid_brier": float(sigmoid["brier"]),
        "isotonic_brier": float(isotonic["brier"]),
        "candidate_created": False,
        "r2_live_key_modified": False,
    }, indent=2))


if __name__ == "__main__":
    main()
