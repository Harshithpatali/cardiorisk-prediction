"""Threshold trade-off audit on shared nested out-of-fold predictions.

The pooled OOF threshold table is descriptive only: selecting a threshold and
reporting it on the same pooled OOF labels is not an independent performance
estimate. The fold-specific threshold results in the nested report remain the
primary threshold evaluation.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score, brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SOURCE = REPORTS / "framingham_nested_calibration_oof_predictions.csv"


def metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold), "recall": recall, "specificity": specificity,
        "precision": precision, "npv": tn / (tn + fn) if tn + fn else 0.0,
        "f1": f1, "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "flagged_n": int(tp + fp), "flagged_pct": float((tp + fp) / len(y)),
    }


def main():
    if not SOURCE.exists():
        raise FileNotFoundError(f"Missing {SOURCE}; run nested evaluation first.")
    frame = pd.read_csv(SOURCE)
    y = frame.pop("y_true").astype(int).to_numpy()
    rows = []
    for col in frame.columns:
        p = np.clip(frame[col].to_numpy(float), 1e-7, 1 - 1e-7)
        thresholds = np.unique(np.r_[0.5, np.quantile(p, np.linspace(0.001, 0.999, 999)), p])
        candidates = [metrics(y, p, t) for t in thresholds]
        policies = {
            "default_0_50": min(candidates, key=lambda m: abs(m["threshold"] - 0.5)),
            "max_f1": max(candidates, key=lambda m: (m["f1"], m["specificity"])),
            "youden_j": max(candidates, key=lambda m: (m["recall"] + m["specificity"] - 1)),
        }
        for target in (0.70, 0.80, 0.90):
            feasible = [m for m in candidates if m["recall"] >= target]
            if feasible:
                policies[f"max_specificity_at_recall_{int(target*100)}"] = max(
                    feasible, key=lambda m: (m["specificity"], m["precision"])
                )
        for target in (0.70, 0.80, 0.90):
            feasible = [m for m in candidates if m["specificity"] >= target]
            if feasible:
                policies[f"max_recall_at_specificity_{int(target*100)}"] = max(
                    feasible, key=lambda m: (m["recall"], m["precision"])
                )
        for policy, m in policies.items():
            rows.append({
                "candidate": col.replace("__", "|"), "policy": policy,
                **m, "roc_auc": float(roc_auc_score(y, p)),
                "pr_auc": float(average_precision_score(y, p)),
                "brier": float(brier_score_loss(y, p)),
            })
    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "framingham_threshold_tradeoff_audit.csv", index=False)
    summary = {
        "n": int(len(y)), "events": int(y.sum()), "prevalence": float(y.mean()),
        "source": SOURCE.name,
        "selection_warning": (
            "This is a descriptive pooled-OOF trade-off table. Do not choose a final "
            "operating threshold from these same pooled labels and quote its metrics as "
            "unbiased. The nested fold-specific threshold evaluation is primary."
        ),
        "policies": sorted(out.policy.unique().tolist()),
        "rows": int(len(out)),
        "candidate_thresholds": out.to_dict(orient="records"),
        "live_model_modified": False,
        "candidate_exported": False,
    }
    (REPORTS / "framingham_threshold_tradeoff_audit.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: summary[k] for k in ("n", "events", "prevalence", "policies", "rows", "live_model_modified", "candidate_exported")}, indent=2))


if __name__ == "__main__":
    main()
