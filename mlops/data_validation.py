"""Data validation and schema integrity check for CineMatch datasets.
"""

from typing import Dict, Any, List, Tuple
import pandas as pd
from mlops.config import QUALITY_GATE_MIN_MOVIES, QUALITY_GATE_MAX_NULL_RATE

REQUIRED_COLUMNS = [
    "id",
    "title",
    "overview",
    "genre_ids",
    "language",
    "vote_average",
    "release_date",
]


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, Dict[str, Any]]:
    """Validate movie dataframe schema, row count, null rates, and uniqueness.

    Returns:
        (is_valid: bool, report: dict)
    """
    errors: List[str] = []
    warnings: List[str] = []

    total_rows = len(df)
    if total_rows < QUALITY_GATE_MIN_MOVIES:
        errors.append(
            f"Dataset too small: found {total_rows} rows, required minimum is {QUALITY_GATE_MIN_MOVIES}."
        )

    # Check for missing required columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {missing_cols}")

    # Check ID uniqueness
    duplicates = 0
    if "id" in df.columns:
        duplicates = int(df["id"].duplicated().sum())
        if duplicates > 0:
            warnings.append(f"Found {duplicates} duplicate movie IDs. Will be deduplicated.")

    # Calculate null rates
    null_rates: Dict[str, float] = {}
    for col in REQUIRED_COLUMNS:
        if col in df.columns:
            rate = float(df[col].isnull().mean())
            null_rates[col] = round(rate, 4)
            if rate > QUALITY_GATE_MAX_NULL_RATE:
                errors.append(
                    f"Column '{col}' null rate {rate:.2%} exceeds threshold {QUALITY_GATE_MAX_NULL_RATE:.2%}"
                )

    is_valid = len(errors) == 0

    report = {
        "is_valid": is_valid,
        "total_rows": total_rows,
        "duplicates": duplicates,
        "null_rates": null_rates,
        "errors": errors,
        "warnings": warnings,
    }
    return is_valid, report
