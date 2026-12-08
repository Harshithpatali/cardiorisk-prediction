import pandas as pd
import pytest
from cardiorisk.data import validate_framingham


def test_valid_dataset_passes(sample_framingham):
    validate_framingham(sample_framingham)


def test_missing_target_fails(sample_framingham):
    with pytest.raises(ValueError, match="target column"):
        validate_framingham(sample_framingham.drop(columns=["TenYearCHD"]))


def test_non_binary_target_fails(sample_framingham):
    sample_framingham.loc[0, "TenYearCHD"] = 2
    with pytest.raises(ValueError, match="binary"):
        validate_framingham(sample_framingham)


def test_missing_target_rows_fail(sample_framingham):
    sample_framingham.loc[0, "TenYearCHD"] = pd.NA
    with pytest.raises(ValueError, match="missing"):
        validate_framingham(sample_framingham)
