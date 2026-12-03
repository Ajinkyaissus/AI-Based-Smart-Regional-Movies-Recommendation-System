"""Unit tests for dataset schema validation."""

import pandas as pd
from mlops.data_validation import validate_dataframe
from mlops.dataset_generator import get_seed_dataset


def test_seed_dataset_validation():
    """Verify that the default seed dataset passes validation without errors."""
    df = get_seed_dataset()
    is_valid, report = validate_dataframe(df)
    assert is_valid is True
    assert len(report["errors"]) == 0
    assert report["total_rows"] >= 10


def test_missing_required_columns():
    """Verify that missing mandatory columns triggers validation failure."""
    df = pd.DataFrame({
        "id": [1, 2, 3],
        "title": ["A", "B", "C"],
        # Missing overview, genre_ids, language, etc.
    })
    is_valid, report = validate_dataframe(df)
    assert is_valid is False
    assert any("Missing required columns" in err for err in report["errors"])


def test_excessive_null_rates():
    """Verify that exceeding maximum null threshold triggers validation failure."""
    df = get_seed_dataset().copy()
    # Set 50% of titles to None
    df.loc[0:len(df) // 2, "title"] = None
    is_valid, report = validate_dataframe(df)
    assert is_valid is False
    assert any("title" in err and "null rate" in err for err in report["errors"])


def test_duplicate_ids_warning():
    """Verify that duplicate movie IDs are detected and reported in warnings."""
    df = get_seed_dataset().copy()
    # Duplicate first row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    is_valid, report = validate_dataframe(df)
    assert report["duplicates"] == 1
    assert any("duplicate movie IDs" in w for w in report["warnings"])
