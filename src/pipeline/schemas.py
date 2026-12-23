"""Data validation schema assertions, range constraints, and non-circularity tests.

Module: src.pipeline.schemas
Checklist: DS-018
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type
import pandas as pd
from pydantic import BaseModel, ValidationError

from src.pipeline.config import (
    CIRCULAR_FEATURE_BLACKLIST,
    SOC_CODE_REGEX,
)

logger = logging.getLogger("pipeline.schemas")
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def validate_unique_keys(
    df: pd.DataFrame,
    key_columns: List[str],
) -> bool:
    """Validate that the specified key columns form a non-null, unique primary key.

    Args:
        df: DataFrame to validate.
        key_columns: List of columns that must uniquely identify each record.

    Returns:
        bool: True if validation passes.

    Raises:
        ValueError: If key columns are missing from the dataframe.
        AssertionError: If null values or duplicate keys exist.
    """
    missing = [c for c in key_columns if c not in df.columns]
    if missing:
        raise ValueError(f"Key validation error: DataFrame missing key column(s): {missing}")

    # Check for nulls in key columns
    null_counts = df[key_columns].isna().sum().to_dict()
    if any(count > 0 for count in null_counts.values()):
        raise AssertionError(f"Key columns contain null values: {null_counts}")

    # Check for duplicates
    dup_mask = df.duplicated(subset=key_columns, keep=False)
    num_dups = dup_mask.sum()
    if num_dups > 0:
        sample_dups = df[dup_mask][key_columns].head(5).to_dict(orient="records")
        raise AssertionError(
            f"Found {num_dups} duplicate rows for primary key {key_columns}. Sample duplicates: {sample_dups}"
        )

    logger.info("validate_unique_keys: PASS - %d rows have strictly unique keys for %s", len(df), key_columns)
    return True


def validate_score_ranges(
    df: pd.DataFrame,
    score_columns: List[str],
    min_val: float = 0.0,
    max_val: float = 100.0,
) -> bool:
    """Validate that all values in the specified score columns fall within [min_val, max_val].

    Args:
        df: DataFrame to validate.
        score_columns: Columns to test.
        min_val: Minimum allowed boundary (inclusive).
        max_val: Maximum allowed boundary (inclusive).

    Returns:
        bool: True if validation passes.

    Raises:
        AssertionError: If any value is out of bounds or non-numeric.
    """
    for col in score_columns:
        if col not in df.columns:
            raise ValueError(f"Score range validation error: column '{col}' not found in DataFrame.")

        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        nan_count = numeric_vals.isna().sum()
        if nan_count > 0:
            raise AssertionError(f"Score column '{col}' contains {nan_count} non-numeric or NaN values.")

        below_min = (numeric_vals < min_val).sum()
        above_max = (numeric_vals > max_val).sum()

        if below_min > 0 or above_max > 0:
            min_found = numeric_vals.min()
            max_found = numeric_vals.max()
            raise AssertionError(
                f"Score range violation in '{col}': values must be in [{min_val}, {max_val}], "
                f"but found min={min_found}, max={max_found} ({below_min} below min, {above_max} above max)"
            )

    logger.info("validate_score_ranges: PASS - All %d columns within [%f, %f]", len(score_columns), min_val, max_val)
    return True


def validate_soc_code_format(
    df: pd.DataFrame,
    soc_col: str = "soc_code",
) -> bool:
    """Validate that all SOC codes in the column match the official XX-XXXX.XX pattern."""
    if soc_col not in df.columns:
        raise ValueError(f"SOC code validation error: column '{soc_col}' not found.")

    soc_strings = df[soc_col].astype(str).str.strip()
    invalid_mask = ~soc_strings.str.match(SOC_CODE_REGEX)
    invalid_count = invalid_mask.sum()

    if invalid_count > 0:
        sample_invalid = soc_strings[invalid_mask].head(5).tolist()
        raise AssertionError(f"Found {invalid_count} invalid SOC codes (expected XX-XXXX.XX). Sample: {sample_invalid}")

    logger.info("validate_soc_code_format: PASS - All %d SOC codes adhere to XX-XXXX.XX", len(df))
    return True


def validate_non_circular_features(
    df: pd.DataFrame,
    blacklisted_terms: Optional[List[str]] = None,
) -> bool:
    """Assert that the feature matrix is strictly non-circular.

    Rules:
        1. No column name may match or contain blacklisted outcome labels (e.g. 'displacement_occurred',
           'chance_of_automation_onet', 'target', 'label').
        2. Features must have non-zero variance (not all identical constants).
        3. Features must be derived from structural occupational dimensions, never from outcome labels.
    """
    blacklist = [b.lower() for b in (blacklisted_terms or CIRCULAR_FEATURE_BLACKLIST)]

    for col in df.columns:
        col_lower = col.strip().lower()
        for term in blacklist:
            if term == col_lower or f"_{term}" in col_lower or f"{term}_" in col_lower:
                raise AssertionError(
                    f"Non-circular validation FAILED: Column '{col}' matches blacklisted circular outcome '{term}'. "
                    "Features must describe occupational tasks/skills, not future outcome labels."
                )

    # Check non-zero variance across numeric features
    numeric_cols = df.select_dtypes(include=["number"]).columns
    for col in numeric_cols:
        if len(df) > 1 and df[col].nunique() <= 1:
            raise AssertionError(f"Feature '{col}' has zero variance across all {len(df)} rows.")

    logger.info("validate_non_circular_features: PASS - %d columns verified strictly non-circular", len(df.columns))
    return True


def validate_pydantic_schema(
    df: pd.DataFrame,
    model_class: Type[BaseModel],
    sample_size: int = 100,
) -> Dict[str, Any]:
    """Validate DataFrame rows against a Pydantic model schema.

    Returns:
        dict: Summary of validation outcome.
    """
    records = df.head(sample_size).to_dict(orient="records")
    validated = 0
    errors = []

    for idx, rec in enumerate(records):
        try:
            model_class(**rec)
            validated += 1
        except ValidationError as e:
            errors.append({"row_index": idx, "error": str(e)})

    status = "PASS" if not errors else "FAIL"
    logger.info(
        "validate_pydantic_schema [%s]: %s (%d / %d valid samples)",
        model_class.__name__,
        status,
        validated,
        len(records),
    )

    if errors:
        raise AssertionError(f"Pydantic schema validation failed for {len(errors)} records: {errors[:3]}")

    return {"status": status, "validated_rows": validated, "sample_size": len(records)}
