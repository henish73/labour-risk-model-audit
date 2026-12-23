"""Raw data ingestion module with explicit column validation and row-count logging.

Module: src.pipeline.ingest
Checklist: DS-014
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
import pandas as pd

from src.pipeline.config import (
    OCCUPATIONS_REQUIRED_COLS,
    RATINGS_REQUIRED_COLS,
    RAW_DATA_DIR,
    TASK_RATINGS_REQUIRED_COLS,
    TECH_SKILLS_REQUIRED_COLS,
)

logger = logging.getLogger("pipeline.ingest")
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


def load_raw_csv(
    file_path: Path | str,
    required_columns: Optional[List[str]] = None,
    encoding: str = "utf-8",
    low_memory: bool = False,
) -> pd.DataFrame:
    """Pure ingestion function that reads a raw CSV with schema validation and row-count logging.

    Args:
        file_path: Path to the target CSV file.
        required_columns: Optional list of column names that must be present in the CSV header.
        encoding: File character encoding (default: utf-8).
        low_memory: Whether pandas reads in chunks internally.

    Returns:
        pd.DataFrame: Loaded raw dataframe.

    Raises:
        FileNotFoundError: If the target file does not exist.
        ValueError: If any required column is missing from the dataset.
    """
    path = Path(file_path)
    if not path.is_file():
        logger.error("File not found: %s", path)
        raise FileNotFoundError(f"Raw dataset file not found at: {path}")

    logger.info("Ingesting raw CSV: %s", path.name)
    df = pd.read_csv(path, encoding=encoding, low_memory=low_memory)

    initial_rows, initial_cols = df.shape
    logger.info(
        "Ingested %s: %d rows, %d columns",
        path.name,
        initial_rows,
        initial_cols,
    )

    if required_columns:
        missing_cols = [col for col in required_columns if col not in df.columns]
        if missing_cols:
            error_msg = (
                f"Validation failed for {path.name}: missing required columns: {missing_cols}. "
                f"Found columns: {list(df.columns)}"
            )
            logger.error(error_msg)
            raise ValueError(error_msg)

    return df


# ---------------------------------------------------------------------------
# Specific Table Loaders (O*NET)
# ---------------------------------------------------------------------------
def load_occupations(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Occupation Data with required column validation."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Occupation Data.csv",
        required_columns=OCCUPATIONS_REQUIRED_COLS,
    )


def load_skills(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Skills ratings table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Skills.csv",
        required_columns=RATINGS_REQUIRED_COLS,
    )


def load_abilities(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Abilities ratings table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Abilities.csv",
        required_columns=RATINGS_REQUIRED_COLS,
    )


def load_knowledge(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Knowledge ratings table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Knowledge.csv",
        required_columns=RATINGS_REQUIRED_COLS,
    )


def load_work_activities(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Work Activities ratings table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Work Activities.csv",
        required_columns=RATINGS_REQUIRED_COLS,
    )


def load_work_context(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Work Context table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Work Context.csv",
        required_columns=RATINGS_REQUIRED_COLS,
    )


def load_technology_skills(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Technology Skills table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Technology Skills.csv",
        required_columns=TECH_SKILLS_REQUIRED_COLS,
    )


def load_task_ratings(raw_dir: Optional[Path] = None) -> pd.DataFrame:
    """Load O*NET Task Ratings table."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / "Task Ratings.csv",
        required_columns=TASK_RATINGS_REQUIRED_COLS,
    )


# ---------------------------------------------------------------------------
# Specific Table Loaders (Kaggle Job Market CSVs)
# ---------------------------------------------------------------------------
def load_kaggle_dataset(
    filename: str,
    raw_dir: Optional[Path] = None,
    required_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load a Kaggle job-market CSV with row logging and optional schema checks."""
    base_dir = raw_dir or RAW_DATA_DIR
    return load_raw_csv(
        base_dir / filename,
        required_columns=required_columns,
    )
