"""Data validation schema tests for unique keys, score ranges, and non-circularity.

Module: tests.test_validation
"""

import pandas as pd
import pytest

from src.pipeline.config import (
    PROCESSED_DATA_DIR,
    OccupationFeatureSchema,
)
from src.pipeline.schemas import (
    validate_non_circular_features,
    validate_pydantic_schema,
    validate_score_ranges,
    validate_soc_code_format,
    validate_unique_keys,
)


def test_validate_unique_keys_pass():
    """Verify unique key validation passes when keys are unique and non-null."""
    df = pd.DataFrame({
        "soc_code": ["11-1011.00", "15-1252.00", "17-2051.00"],
        "title": ["CEO", "Dev", "Engineer"],
    })
    assert validate_unique_keys(df, ["soc_code"]) is True


def test_validate_unique_keys_duplicate_fail():
    """Verify unique key validation raises AssertionError on duplicates."""
    df = pd.DataFrame({
        "soc_code": ["11-1011.00", "11-1011.00"],
        "title": ["CEO 1", "CEO 2"],
    })
    with pytest.raises(AssertionError, match="duplicate rows"):
        validate_unique_keys(df, ["soc_code"])


def test_validate_unique_keys_null_fail():
    """Verify unique key validation raises AssertionError on null keys."""
    df = pd.DataFrame({
        "soc_code": ["11-1011.00", None],
        "title": ["CEO", "Unknown"],
    })
    with pytest.raises(AssertionError, match="contain null values"):
        validate_unique_keys(df, ["soc_code"])


def test_validate_soc_code_format():
    """Verify SOC code regex validation."""
    valid_df = pd.DataFrame({"soc_code": ["11-1011.00", "15-1252.00"]})
    assert validate_soc_code_format(valid_df, "soc_code") is True

    invalid_df = pd.DataFrame({"soc_code": ["11-1011", "INVALID", "15-1252.000"]})
    with pytest.raises(AssertionError, match="invalid SOC codes"):
        validate_soc_code_format(invalid_df, "soc_code")


def test_validate_score_ranges_pass():
    """Verify score range validation passes when values are within [0, 100]."""
    df = pd.DataFrame({
        "score_1": [0.0, 50.0, 100.0],
        "score_2": [10.5, 99.9, 0.1],
    })
    assert validate_score_ranges(df, ["score_1", "score_2"], min_val=0.0, max_val=100.0) is True


def test_validate_score_ranges_out_of_bounds():
    """Verify score range validation fails when values fall outside boundaries."""
    df_low = pd.DataFrame({"score": [-0.5, 50.0]})
    with pytest.raises(AssertionError, match="range violation"):
        validate_score_ranges(df_low, ["score"], min_val=0.0, max_val=100.0)

    df_high = pd.DataFrame({"score": [50.0, 105.0]})
    with pytest.raises(AssertionError, match="range violation"):
        validate_score_ranges(df_high, ["score"], min_val=0.0, max_val=100.0)


def test_validate_non_circular_features_pass():
    """Verify non-circularity passes on clean occupational feature sets."""
    df = pd.DataFrame({
        "soc_code": ["15-1252.00", "11-1011.00"],
        "cognitive_skills_score": [85.0, 90.0],
        "technical_skills_score": [95.0, 60.0],
        "tech_skills_count": [12, 5],
    })
    assert validate_non_circular_features(df) is True


def test_validate_non_circular_features_blacklist_fail():
    """Verify non-circularity fails when circular outcome labels are present."""
    circular_df = pd.DataFrame({
        "soc_code": ["15-1252.00", "11-1011.00"],
        "cognitive_skills_score": [85.0, 90.0],
        "displacement_occurred": [1, 0],  # Circular synthetic target
    })
    with pytest.raises(AssertionError, match="matches blacklisted circular outcome"):
        validate_non_circular_features(circular_df)


def test_validate_pydantic_schema():
    """Verify Pydantic row validation for OccupationFeatureSchema."""
    valid_records = pd.DataFrame([{
        "soc_code": "15-1252.00",
        "title": "Software Developers",
        "cognitive_skills_score": 85.0,
        "technical_skills_score": 95.0,
        "social_skills_score": 75.0,
        "resource_mgmt_skills_score": 60.0,
        "complex_problem_solving_score": 85.0,
        "cognitive_abilities_score": 90.0,
        "physical_abilities_score": 30.0,
        "info_input_activities_score": 85.0,
        "mental_process_activities_score": 90.0,
        "work_output_activities_score": 70.0,
        "interaction_activities_score": 65.0,
        "routine_automation_exposure_proxy": 50.0,
        "tech_skills_count": 15,
        "hot_tech_count": 5,
        "in_demand_tech_count": 3,
    }])

    report = validate_pydantic_schema(valid_records, OccupationFeatureSchema)
    assert report["status"] == "PASS"
    assert report["validated_rows"] == 1


def test_processed_features_parquet_if_exists():
    """Integration check: If occupation_features.parquet exists, validate all DS-018 contracts."""
    parquet_path = PROCESSED_DATA_DIR / "occupation_features.parquet"
    if parquet_path.is_file():
        df = pd.read_parquet(parquet_path)
        assert len(df) > 900
        validate_unique_keys(df, ["soc_code"])
        validate_soc_code_format(df, "soc_code")
        validate_non_circular_features(df)

        score_cols = [
            "cognitive_skills_score",
            "technical_skills_score",
            "social_skills_score",
            "routine_automation_exposure_proxy",
        ]
        validate_score_ranges(df, score_cols, min_val=0.0, max_val=100.0)
        validate_pydantic_schema(df, OccupationFeatureSchema, sample_size=50)
