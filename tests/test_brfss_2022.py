import numpy as np
import pandas as pd
import pytest

from scripts.build_brfss_2022_model import prepare_frame, TARGET


def sample_raw():
    return pd.DataFrame({
        "CVDINFR4": [1, 2, 7, 9],
        "_AGEG5YR": [8, 5, 10, 7],
        "PHYSHLTH": [88, 0, 77, 5],
        "MENTHLTH": [0, 88, 99, 3],
        "SLEPTIM1": [7, 8, 99, 6],
        "_BMI5": [2500, 3100, 2700, 0],
        "SEXVAR": [1, 2, 1, 2],
        "GENHLTH": [1, 3, 7, 5],
        "_RFSMOK3": [1, 2, 9, 1],
        "EXERANY2": [1, 2, 1, 2],
        "CVDSTRK3": [2, 1, 2, 2],
        "DIABETE4": [3, 1, 7, 4],
        "DIFFWALK": [2, 1, 2, 2],
        "ASTHMA3": [2, 1, 2, 2],
        "CHCKDNY2": [2, 1, 2, 2],
        "HAVARTH4": [2, 1, 2, 2],
        "ADDEPEV3": [2, 1, 2, 2],
        "_LLCPWT": [1.0, 2.0, 1.0, 1.0],
        "_STSTR": [1, 1, 1, 1],
        "_PSU": [1, 2, 3, 4],
    })


def test_target_is_heart_attack_only_and_unknowns_are_removed():
    frame, quality = prepare_frame(sample_raw())
    assert frame[TARGET].tolist() == [1, 0]
    assert quality["labelled_rows"] == 2
    assert quality["positive_rows"] == 1


def test_special_health_day_codes_are_handled():
    frame, _ = prepare_frame(sample_raw())
    assert frame.iloc[0]["PHYSHLTH"] == 0
    assert frame.iloc[1]["MENTHLTH"] == 0


def test_angina_is_not_used_as_a_predictor():
    frame, quality = prepare_frame(sample_raw())
    assert "CVDCRHD4" not in frame.columns
    assert "CVDCRHD4" in quality["excluded_variables"]


def test_invalid_target_is_not_imputed():
    raw = sample_raw()
    raw.loc[0, "CVDINFR4"] = 7
    frame, _ = prepare_frame(raw)
    assert frame[TARGET].isin([0, 1]).all()
    assert len(frame) == 1
