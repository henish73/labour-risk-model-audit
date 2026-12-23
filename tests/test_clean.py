"""Unit tests for pipeline cleaning, normalization, and parquet serialization.

Module: tests.test_clean
"""

import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.pipeline.clean import (
    clean_kaggle_table,
    clean_na_strings,
    clean_onet_occupations,
    clean_onet_ratings,
    clean_technology_skills,
    normalize_scale_scores,
    standardize_column_names,
    write_parquet,
)


def test_clean_na_strings():
    """Verify that literal 'None', 'null', 'nan', '', etc. are replaced by np.nan."""
    df = pd.DataFrame({
        "str_col": ["valid", "None", " none ", "NULL", "nan", "N/A", "keep me"],
        "num_col": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0],
    })

    cleaned = clean_na_strings(df)
    assert cleaned["str_col"].iloc[0] == "valid"
    assert pd.isna(cleaned["str_col"].iloc[1])
    assert pd.isna(cleaned["str_col"].iloc[2])
    assert pd.isna(cleaned["str_col"].iloc[3])
    assert pd.isna(cleaned["str_col"].iloc[4])
    assert pd.isna(cleaned["str_col"].iloc[5])
    assert cleaned["str_col"].iloc[6] == "keep me"


def test_standardize_column_names():
    """Verify conversion of raw O*NET headers to snake_case."""
    df = pd.DataFrame(columns=[
        "O*NET-SOC Code",
        "Element ID",
        "Scale ID",
        "Data Value",
        "Recommend Suppress",
        "Random Column (Test)%",
    ])

    standardized = standardize_column_names(df)
    expected = [
        "soc_code",
        "element_id",
        "scale_id",
        "data_value",
        "recommend_suppress",
        "random_column_testpct",
    ]
    assert list(standardized.columns) == expected


def test_normalize_scale_scores():
    """Verify that IM (1..5) and LV (0..7) are normalized correctly to [0, 100]."""
    df = pd.DataFrame({
        "scale_id": ["IM", "IM", "IM", "LV", "LV", "LV"],
        "data_value": [1.0, 3.0, 5.0, 0.0, 3.5, 7.0],
    })

    norm_df = normalize_scale_scores(df)
    expected_scores = [0.0, 50.0, 100.0, 0.0, 50.0, 100.0]
    np.testing.assert_allclose(norm_df["normalized_score"].values, expected_scores)


def test_clean_onet_occupations():
    """Verify occupation cleaning, SOC regex validation, and deduplication."""
    df = pd.DataFrame({
        "O*NET-SOC Code": [" 11-1011.00 ", "11-1011.00", "INVALID_SOC", "15-1252.00", None],
        "Title": ["Chief Executives", "Chief Executives Dup", "Bad Entry", "Software Developers", "None"],
        "Description": ["Desc 1", "Desc 2", "Desc 3", "Desc 4", "Desc 5"],
    })

    cleaned = clean_onet_occupations(df)
    # Should keep only 2 unique valid SOC codes: 11-1011.00 and 15-1252.00
    assert len(cleaned) == 2
    assert set(cleaned["soc_code"]) == {"11-1011.00", "15-1252.00"}
    assert cleaned["soc_code"].iloc[0] == "11-1011.00"
    assert cleaned["title"].iloc[0] == "Chief Executives"


def test_clean_onet_ratings_suppression_and_types():
    """Verify suppression filtering, type casting, and scale normalization in ratings."""
    df = pd.DataFrame({
        "O*NET-SOC Code": ["11-1011.00", "11-1011.00", "11-1011.00", "11-1011.00"],
        "Element ID": ["2.A.1.a", "2.A.1.a", "2.A.1.b", "2.A.1.c"],
        "Scale ID": ["IM", "LV", "IM", "IM"],
        "Data Value": ["4.0", "3.5", "5.0", "2.0"],
        "Recommend Suppress": ["N", "N", "Y", "N"],
        "Not Relevant": ["nan", "N", "nan", "Y"],
        "Standard Error": ["0.12", "0.15", "None", "0.05"],
    })

    cleaned = clean_onet_ratings(df, table_name="Skills", filter_suppressed=True)
    # Row 3 with Recommend Suppress == 'Y' should be dropped
    assert len(cleaned) == 3
    assert all(cleaned["recommend_suppress"] == False)
    assert cleaned["data_value"].dtype == float
    assert cleaned["standard_error"].isna().sum() == 0  # Only row 3 had 'None' and was dropped
    assert "normalized_score" in cleaned.columns
    # Row 1: IM value 4.0 -> (4.0-1)/4 * 100 = 75.0
    assert cleaned["normalized_score"].iloc[0] == pytest.approx(75.0)


def test_clean_technology_skills():
    """Verify tech skill cleaning and boolean flag conversion."""
    df = pd.DataFrame({
        "O*NET-SOC Code": ["15-1252.00", "15-1252.00", "15-1252.00"],
        "Title": ["Software Dev", "Software Dev", "Software Dev"],
        "Example": ["Python", "Python", "SQL"],
        "Commodity Code": [43232408, 43232408, 43232306],
        "Hot Technology": ["Y", "Y", "N"],
        "In Demand": ["N", "N", "Y"],
    })

    cleaned = clean_technology_skills(df)
    # Duplicate (15-1252.00, Python) should be dropped
    assert len(cleaned) == 2
    assert cleaned["hot_technology"].tolist() == [True, False]
    assert cleaned["in_demand"].tolist() == [False, True]


def test_clean_kaggle_table():
    """Verify Kaggle table cleaning replaces 'None' strings and deduplicates."""
    df = pd.DataFrame({
        "Job Title": ["Data Scientist", "Data Scientist", "ML Engineer"],
        "Salary": ["120000", "120000", "140000"],
        "Remote": ["None", "None", "Full"],
    })

    cleaned = clean_kaggle_table(df, dataset_name="test_kaggle")
    assert len(cleaned) == 2
    assert pd.isna(cleaned["remote"].iloc[0])
    assert cleaned["remote"].iloc[1] == "Full"


def test_write_parquet(tmp_path: Path):
    """Verify writing DataFrame to Parquet format and reading it back."""
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    out_file = tmp_path / "test.parquet"

    saved_path = write_parquet(df, out_file)
    assert saved_path.is_file()

    read_back = pd.read_parquet(saved_path)
    pd.testing.assert_frame_equal(df, read_back)
