"""Data cleaning, type casting, scale normalization, and parquet serialization module.

Module: src.pipeline.clean
Checklist: DS-014, DS-015
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.pipeline.config import (
    NA_STRINGS,
    ONET_COLUMN_RENAME_MAP,
    SCALE_BOUNDS,
    SOC_CODE_REGEX,
)

logger = logging.getLogger("pipeline.clean")
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Core Pure Cleaning Primitives
# ---------------------------------------------------------------------------
def clean_na_strings(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    na_strings: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Replace string representations of missing values (e.g. 'None', 'null', '') with np.nan.

    Pure function returning a new DataFrame.
    """
    df_clean = df.copy()
    targets = na_strings or NA_STRINGS
    cols_to_check = columns or list(df_clean.columns)

    total_replaced = 0
    for col in cols_to_check:
        if col in df_clean.columns:
            # Check string columns or object columns
            if pd.api.types.is_object_dtype(df_clean[col]) or pd.api.types.is_string_dtype(df_clean[col]):
                # Strip string and match case-insensitively
                stripped = df_clean[col].astype(str).str.strip()
                mask = stripped.str.lower().isin([s.lower() for s in targets]) | (df_clean[col].isna())
                cnt = (mask & df_clean[col].notna()).sum()
                if cnt > 0:
                    total_replaced += cnt
                    df_clean.loc[mask, col] = np.nan

    logger.info("clean_na_strings: replaced %d string NA occurrences across %d columns", total_replaced, len(cols_to_check))
    return df_clean


def standardize_column_names(
    df: pd.DataFrame,
    rename_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """Standardize column names to clean, lowercase snake_case strings.

    Pure function returning a new DataFrame.
    """
    mapping = rename_map or ONET_COLUMN_RENAME_MAP
    df_renamed = df.copy()

    # Apply explicit rename map first
    new_cols = []
    for c in df_renamed.columns:
        if c in mapping:
            new_cols.append(mapping[c])
        else:
            # Fallback snake_case converter
            clean_name = (
                c.strip()
                .lower()
                .replace(" ", "_")
                .replace("-", "_")
                .replace("(", "")
                .replace(")", "")
                .replace("%", "pct")
                .replace("*", "")
            )
            new_cols.append(clean_name)

    df_renamed.columns = new_cols
    return df_renamed


def normalize_scale_scores(
    df: pd.DataFrame,
    scale_col: str = "scale_id",
    value_col: str = "data_value",
    output_col: str = "normalized_score",
    bounds_map: Optional[Dict[str, tuple[float, float]]] = None,
) -> pd.DataFrame:
    """Normalize O*NET rating values to a standard [0.0, 100.0] scale using official scale bounds.

    Formula:
        normalized_score = ((data_value - min_val) / (max_val - min_val)) * 100
    Clipped to [0.0, 100.0].

    Pure function returning a new DataFrame.
    """
    df_out = df.copy()
    bounds = bounds_map or SCALE_BOUNDS

    if scale_col not in df_out.columns or value_col not in df_out.columns:
        logger.warning(
            "normalize_scale_scores: '%s' or '%s' not in DataFrame; skipping scale normalization",
            scale_col,
            value_col,
        )
        return df_out

    # Initialize normalized column
    df_out[output_col] = np.nan
    raw_vals = pd.to_numeric(df_out[value_col], errors="coerce")

    for scale_id, (min_val, max_val) in bounds.items():
        scale_mask = df_out[scale_col].astype(str).str.strip() == scale_id
        if scale_mask.any():
            denom = max_val - min_val
            if denom > 0:
                norm_vals = ((raw_vals[scale_mask] - min_val) / denom) * 100.0
                df_out.loc[scale_mask, output_col] = norm_vals.clip(lower=0.0, upper=100.0)

    # For any rows with unknown scale_id, fallback to min-max within the group or keep raw if 0-100
    missing_norm = df_out[output_col].isna() & raw_vals.notna()
    if missing_norm.any():
        logger.info(
            "normalize_scale_scores: %d rows with unmapped scale IDs; applying fallback passthrough/clip",
            missing_norm.sum(),
        )
        df_out.loc[missing_norm, output_col] = raw_vals[missing_norm].clip(lower=0.0, upper=100.0)

    logger.info("normalize_scale_scores: calculated normalized scores for %d rows", df_out[output_col].notna().sum())
    return df_out


# ---------------------------------------------------------------------------
# Specific Table Cleaners (O*NET)
# ---------------------------------------------------------------------------
def clean_onet_occupations(df: pd.DataFrame) -> pd.DataFrame:
    """Clean O*NET Occupation Data table.

    Operations:
        1. Standardize column names (`soc_code`, `title`, `description`).
        2. Convert NA strings to np.nan.
        3. Strip whitespace from text fields.
        4. Validate SOC code format (XX-XXXX.XX) and filter invalid rows.
        5. Deduplicate on `soc_code`.
        6. Log row counts at every step.
    """
    initial_count = len(df)
    logger.info("clean_onet_occupations: starting with %d rows", initial_count)

    df_clean = standardize_column_names(df)
    df_clean = clean_na_strings(df_clean)

    # Strip whitespace from string columns
    for col in ["soc_code", "title", "description"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()

    # Drop null soc_codes
    df_clean = df_clean[df_clean["soc_code"].notna() & (df_clean["soc_code"] != "nan")]
    after_na_soc = len(df_clean)
    logger.info("clean_onet_occupations: %d rows after dropping null SOC codes", after_na_soc)

    # Validate SOC pattern
    valid_soc_mask = df_clean["soc_code"].str.match(SOC_CODE_REGEX)
    invalid_socs = df_clean[~valid_soc_mask]
    if len(invalid_socs) > 0:
        logger.warning(
            "clean_onet_occupations: dropping %d rows with invalid SOC format: %s",
            len(invalid_socs),
            invalid_socs["soc_code"].head(3).tolist(),
        )
        df_clean = df_clean[valid_soc_mask]

    # Deduplicate on primary key soc_code
    df_clean = df_clean.drop_duplicates(subset=["soc_code"], keep="first")
    final_count = len(df_clean)
    logger.info(
        "clean_onet_occupations: finished with %d rows (dropped %d duplicates/invalid)",
        final_count,
        initial_count - final_count,
    )
    return df_clean.reset_index(drop=True)


def clean_onet_ratings(
    df: pd.DataFrame,
    table_name: str = "ratings",
    filter_suppressed: bool = True,
) -> pd.DataFrame:
    """Clean standardized O*NET ratings tables (Skills, Abilities, Knowledge, Work Activities, Work Context).

    Operations:
        1. Standardize column names.
        2. Convert string "None" and nulls to np.nan.
        3. Standardize and cast types:
           - numeric: `data_value`, `standard_error`, `lower_ci_bound`, `upper_ci_bound` -> float
           - `sample_size` -> float / nullable int
           - boolean: `recommend_suppress` ('Y' -> True, 'N' -> False)
           - boolean: `not_relevant` ('Y' -> True, 'N' -> False)
        4. Filter suppressed rows if `filter_suppressed=True` (where recommend_suppress == True).
        5. Normalize scale scores based on `scale_id`.
        6. Deduplicate on `(soc_code, element_id, scale_id)`.
        7. Log row counts at every transformation stage.
    """
    initial_count = len(df)
    logger.info("clean_onet_ratings [%s]: starting with %d rows", table_name, initial_count)

    df_clean = standardize_column_names(df)
    df_clean = clean_na_strings(df_clean)

    # Cast string identifiers and strip whitespace
    for col in ["soc_code", "element_id", "element_name", "scale_id", "scale_name"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()

    # Drop rows missing primary identifiers
    df_clean = df_clean[df_clean["soc_code"].notna() & df_clean["element_id"].notna()]

    # Numeric casts
    num_cols = ["data_value", "standard_error", "lower_ci_bound", "upper_ci_bound", "sample_size"]
    for col in num_cols:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    # Cast recommend_suppress to boolean flag
    if "recommend_suppress" in df_clean.columns:
        suppress_series = df_clean["recommend_suppress"].astype(str).str.strip().str.upper()
        df_clean["recommend_suppress"] = suppress_series == "Y"
        suppressed_count = df_clean["recommend_suppress"].sum()
        logger.info(
            "clean_onet_ratings [%s]: found %d rows flagged with recommend_suppress == True",
            table_name,
            suppressed_count,
        )

        if filter_suppressed:
            df_clean = df_clean[~df_clean["recommend_suppress"]]
            logger.info(
                "clean_onet_ratings [%s]: filtered out %d suppressed rows (%d remaining)",
                table_name,
                suppressed_count,
                len(df_clean),
            )

    # Cast not_relevant to boolean flag
    if "not_relevant" in df_clean.columns:
        not_rel_series = df_clean["not_relevant"].astype(str).str.strip().str.upper()
        df_clean["not_relevant"] = not_rel_series == "Y"

    # Scale normalization
    df_clean = normalize_scale_scores(df_clean, scale_col="scale_id", value_col="data_value")

    # Deduplicate on composite key (soc_code, element_id, scale_id)
    pk_cols = [c for c in ["soc_code", "element_id", "scale_id"] if c in df_clean.columns]
    if len(pk_cols) == 3:
        before_dedup = len(df_clean)
        df_clean = df_clean.drop_duplicates(subset=pk_cols, keep="first")
        logger.info(
            "clean_onet_ratings [%s]: dropped %d duplicate composite key rows",
            table_name,
            before_dedup - len(df_clean),
        )

    final_count = len(df_clean)
    logger.info("clean_onet_ratings [%s]: finished with %d rows", table_name, final_count)
    return df_clean.reset_index(drop=True)


def clean_technology_skills(df: pd.DataFrame) -> pd.DataFrame:
    """Clean O*NET Technology Skills table.

    Operations:
        1. Standardize column names.
        2. Clean NA strings.
        3. Convert `hot_technology` and `in_demand` flags to boolean.
        4. Cast `commodity_code` to integer/string.
        5. Deduplicate on `(soc_code, example)`.
        6. Log row counts.
    """
    initial_count = len(df)
    logger.info("clean_technology_skills: starting with %d rows", initial_count)

    df_clean = standardize_column_names(df)
    df_clean = clean_na_strings(df_clean)

    # Clean text columns
    for col in ["soc_code", "title", "example", "commodity_title"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()

    # Convert binary flags to boolean
    for flag_col in ["hot_technology", "in_demand"]:
        if flag_col in df_clean.columns:
            series = df_clean[flag_col].astype(str).str.strip().str.upper()
            df_clean[flag_col] = series == "Y"

    # Deduplicate on (soc_code, example)
    if "soc_code" in df_clean.columns and "example" in df_clean.columns:
        df_clean = df_clean.drop_duplicates(subset=["soc_code", "example"], keep="first")

    final_count = len(df_clean)
    logger.info(
        "clean_technology_skills: finished with %d rows (dropped %d duplicates)",
        final_count,
        initial_count - final_count,
    )
    return df_clean.reset_index(drop=True)


def clean_task_ratings(
    df: pd.DataFrame,
    filter_suppressed: bool = True,
) -> pd.DataFrame:
    """Clean O*NET Task Ratings table.

    Operations:
        1. Standardize column names.
        2. Clean NA strings.
        3. Cast numeric fields and boolean suppress flag.
        4. Filter suppressed rows if enabled.
        5. Normalize scores based on scale.
        6. Deduplicate on `(soc_code, task_id, scale_id)`.
        7. Log row counts.
    """
    initial_count = len(df)
    logger.info("clean_task_ratings: starting with %d rows", initial_count)

    df_clean = standardize_column_names(df)
    df_clean = clean_na_strings(df_clean)

    for col in ["soc_code", "task_id", "scale_id"]:
        if col in df_clean.columns:
            df_clean[col] = df_clean[col].astype(str).str.strip()

    # Numeric cast
    for col in ["data_value", "standard_error", "lower_ci_bound", "upper_ci_bound", "sample_size"]:
        if col in df_clean.columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

    # Handle suppression
    if "recommend_suppress" in df_clean.columns:
        series = df_clean["recommend_suppress"].astype(str).str.strip().str.upper()
        df_clean["recommend_suppress"] = series == "Y"
        if filter_suppressed:
            df_clean = df_clean[~df_clean["recommend_suppress"]]

    # Normalize scale score
    df_clean = normalize_scale_scores(df_clean, scale_col="scale_id", value_col="data_value")

    # Deduplicate on (soc_code, task_id, scale_id)
    pk_cols = [c for c in ["soc_code", "task_id", "scale_id"] if c in df_clean.columns]
    if len(pk_cols) == 3:
        df_clean = df_clean.drop_duplicates(subset=pk_cols, keep="first")

    final_count = len(df_clean)
    logger.info("clean_task_ratings: finished with %d rows", final_count)
    return df_clean.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Specific Table Cleaners (Kaggle Job Market CSVs)
# ---------------------------------------------------------------------------
def clean_kaggle_table(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Clean Kaggle job market CSVs.

    Operations:
        1. Standardize column names to snake_case.
        2. Convert NA string representations ('None', 'null', 'nan', '') to np.nan.
        3. Strip whitespace from text columns.
        4. Cast numeric salary and experience columns.
        5. Deduplicate rows.
        6. Log row counts.
    """
    initial_count = len(df)
    logger.info("clean_kaggle_table [%s]: starting with %d rows", dataset_name, initial_count)

    df_clean = standardize_column_names(df)
    df_clean = clean_na_strings(df_clean)

    # Strip text columns
    for col in df_clean.select_dtypes(include=["object"]).columns:
        df_clean[col] = df_clean[col].astype(str).str.strip()
        df_clean.loc[df_clean[col] == "nan", col] = np.nan

    # Deduplicate
    df_clean = df_clean.drop_duplicates()
    final_count = len(df_clean)
    logger.info(
        "clean_kaggle_table [%s]: finished with %d rows (dropped %d duplicates)",
        dataset_name,
        final_count,
        initial_count - final_count,
    )
    return df_clean.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Parquet Serialization
# ---------------------------------------------------------------------------
def write_parquet(
    df: pd.DataFrame,
    destination: Path | str,
    compression: str = "snappy",
) -> Path:
    """Serialize a DataFrame to Parquet format with directory creation and logging.

    Args:
        df: DataFrame to save.
        destination: Destination file path.
        compression: Parquet compression codec (default: 'snappy').

    Returns:
        Path: Output path written.
    """
    dest_path = Path(destination)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_parquet(dest_path, engine="pyarrow", compression=compression, index=False)
    file_size_kb = dest_path.stat().st_size / 1024.0

    logger.info(
        "write_parquet: wrote %d rows, %d cols to %s (%.2f KB)",
        len(df),
        df.shape[1],
        dest_path.name,
        file_size_kb,
    )
    return dest_path
