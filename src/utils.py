"""Shared data loading, validation, preprocessing, and visualization helpers."""

from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

SUBJECT_COLUMNS = [
    "math",
    "science",
    "cs",
    "band",
    "english",
    "history",
    "spanish",
    "physed",
]

STEM_COLUMNS = ["math", "science", "cs"]
HUMANITIES_COLUMNS = ["english", "history", "spanish"]
ELECTIVE_COLUMNS = ["band", "physed"]


def resolve_project_root() -> Path:
    """Resolve the repository root whether called from root or notebooks/."""
    cwd = Path.cwd().resolve()
    if (cwd / "dataset" / "student_grades.csv").exists():
        return cwd
    if (cwd.parent / "dataset" / "student_grades.csv").exists():
        return cwd.parent
    raise FileNotFoundError(
        "Could not locate dataset/student_grades.csv from current working directory."
    )


def load_student_grades(data_path: Path | None = None) -> pd.DataFrame:
    """Load the student grades dataset and validate expected schema."""
    root = resolve_project_root()
    path = data_path or (root / "dataset" / "student_grades.csv")
    df = pd.read_csv(path)

    expected_cols = ["student_id"] + SUBJECT_COLUMNS
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    return df


def prepare_feature_matrix(
    df: pd.DataFrame,
    handle_missing: str = "median",
) -> tuple[pd.Series, pd.DataFrame, np.ndarray, StandardScaler]:
    """
    Separate student_id from the 8 subject columns, handle missing values if any,
    and apply StandardScaler (mean=0, std=1) to the feature matrix.
    """
    student_ids = df["student_id"].copy()
    X_raw = df[SUBJECT_COLUMNS].copy()

    if X_raw.isnull().any().any():
        if handle_missing == "median":
            X_raw = X_raw.fillna(X_raw.median(numeric_only=True))
        elif handle_missing == "drop":
            valid_idx = X_raw.dropna().index
            X_raw = X_raw.loc[valid_idx]
            student_ids = student_ids.loc[valid_idx]
        else:
            raise ValueError(f"Unsupported handle_missing strategy: {handle_missing}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    return student_ids, X_raw, X_scaled, scaler


def ensure_output_dirs() -> tuple[Path, Path]:
    """Ensure outputs/figures and outputs/tables exist and return their paths."""
    root = resolve_project_root()
    figures_dir = root / "outputs" / "figures"
    tables_dir = root / "outputs" / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    return figures_dir, tables_dir
