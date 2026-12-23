"""Unit tests for pipeline ingestion module.

Module: tests.test_ingest
"""

import pytest
import pandas as pd
from pathlib import Path

from src.pipeline.ingest import (
    load_raw_csv,
    load_occupations,
    load_skills,
    load_technology_skills,
)
from src.pipeline.config import RAW_DATA_DIR


def test_load_raw_csv_file_not_found(tmp_path: Path):
    """Test that attempting to load a non-existent file raises FileNotFoundError."""
    non_existent = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Raw dataset file not found"):
        load_raw_csv(non_existent)


def test_load_raw_csv_missing_required_columns(tmp_path: Path):
    """Test that missing required columns triggers a descriptive ValueError."""
    test_csv = tmp_path / "sample.csv"
    test_csv.write_text("col_a,col_b\n1,2\n3,4\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required columns"):
        load_raw_csv(test_csv, required_columns=["col_a", "missing_col"])


def test_load_raw_csv_success(tmp_path: Path):
    """Test successful CSV ingestion with required columns."""
    test_csv = tmp_path / "sample.csv"
    test_csv.write_text("col_a,col_b\n10,hello\n20,world\n", encoding="utf-8")

    df = load_raw_csv(test_csv, required_columns=["col_a", "col_b"])
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 2
    assert list(df.columns) == ["col_a", "col_b"]
    assert df["col_a"].tolist() == [10, 20]


def test_load_occupations_real_data():
    """Verify loading real O*NET Occupation Data table."""
    df = load_occupations(RAW_DATA_DIR)
    assert len(df) > 900
    assert "O*NET-SOC Code" in df.columns
    assert "Title" in df.columns


def test_load_skills_real_data():
    """Verify loading real O*NET Skills table."""
    df = load_skills(RAW_DATA_DIR)
    assert len(df) > 10000
    assert "Element ID" in df.columns
    assert "Scale ID" in df.columns
    assert "Data Value" in df.columns


def test_load_technology_skills_real_data():
    """Verify loading real O*NET Technology Skills table."""
    df = load_technology_skills(RAW_DATA_DIR)
    assert len(df) > 5000
    assert "Example" in df.columns
    assert "Commodity Code" in df.columns
