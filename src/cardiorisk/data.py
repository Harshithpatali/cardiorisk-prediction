"""Input loading and strict dataset validation."""
from pathlib import Path
import pandas as pd

TARGET = "TenYearCHD"


def load_framingham(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Framingham dataset not found: {path}")
    frame = pd.read_csv(path)
    validate_framingham(frame)
    return frame


def validate_framingham(frame: pd.DataFrame) -> None:
    if frame.empty:
        raise ValueError("Framingham dataset is empty.")
    if TARGET not in frame.columns:
        raise ValueError(f"Required target column {TARGET!r} is missing.")
    if frame[TARGET].isna().any():
        raise ValueError("Target contains missing values; target rows must be resolved explicitly.")
    values = set(pd.to_numeric(frame[TARGET], errors="coerce").dropna().unique().tolist())
    if not values.issubset({0, 1}) or not values:
        raise ValueError(f"{TARGET} must contain only binary values 0 and 1.")
    if len(values) != 2:
        raise ValueError("Both outcome classes are required.")
    if len(frame) < 100:
        raise ValueError("At least 100 rows are required for a meaningful development split.")
    if frame.drop(columns=[TARGET]).select_dtypes(include="number").shape[1] == 0:
        raise ValueError("No numeric predictor columns were found.")
