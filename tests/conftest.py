import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_framingham():
    rng = np.random.default_rng(17)
    n = 500
    age = rng.integers(30, 70, n)
    sysbp = rng.normal(130, 18, n)
    smoke = rng.integers(0, 2, n)
    logit = -5.0 + 0.045 * age + 0.012 * sysbp + 0.55 * smoke
    p = 1 / (1 + np.exp(-logit))
    target = rng.binomial(1, p)
    frame = pd.DataFrame({
        "age": age, "sysBP": sysbp, "currentSmoker": smoke,
        "totChol": rng.normal(220, 35, n), "TenYearCHD": target,
    })
    frame.loc[rng.choice(n, 25, replace=False), "totChol"] = np.nan
    return frame
