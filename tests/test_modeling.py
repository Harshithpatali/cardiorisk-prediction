import json
import joblib
import numpy as np
from cardiorisk.modeling import train_and_evaluate


def test_train_evaluate_and_reload(sample_framingham, tmp_path):
    report = train_and_evaluate(sample_framingham, tmp_path)
    assert report["target"] == "TenYearCHD"
    assert 0 <= report["holdout"]["roc_auc"] <= 1
    assert 0 <= report["holdout"]["average_precision"] <= 1
    assert report["holdout"]["n"] > 0
    assert (tmp_path / "framingham_model.joblib").is_file()
    assert (tmp_path / "evaluation.json").is_file()
    assert (tmp_path / "MODEL_CARD.md").is_file()
    stored = json.loads((tmp_path / "evaluation.json").read_text())
    model = joblib.load(tmp_path / "framingham_model.joblib")
    assert stored["feature_names"] == model["feature_names"]
    probabilities = model["model"].predict_proba(sample_framingham[model["feature_names"]].iloc[:8])[:, 1]
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
