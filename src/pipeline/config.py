"""Configuration, path constants, and schema definitions for the data pipeline.

Module: src.pipeline.config
Checklist: DS-014, DS-015, DS-018
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple
from pydantic import BaseModel, Field, field_validator
import re


# ---------------------------------------------------------------------------
# Path Constants
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_DIR: Path = REPO_ROOT / "data" / "raw"
PROCESSED_DATA_DIR: Path = REPO_ROOT / "data" / "processed"
ARCHIVE_DATA_DIR: Path = PROCESSED_DATA_DIR / "archive"

# ---------------------------------------------------------------------------
# String NA Literals
# ---------------------------------------------------------------------------
# Standard string representations of nulls across O*NET and Kaggle datasets.
NA_STRINGS: List[str] = [
    "",
    "none",
    "None",
    "NONE",
    "null",
    "Null",
    "NULL",
    "nan",
    "NaN",
    "NAN",
    "n/a",
    "N/A",
    "NA",
    "undefined",
    "unknown",
]

# ---------------------------------------------------------------------------
# O*NET Scale Reference Bounds
# ---------------------------------------------------------------------------
# Maps Scale ID to (minimum_raw_value, maximum_raw_value)
# Source: Scales Reference.csv from O*NET Resource Center.
SCALE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "IM": (1.0, 5.0),    # Importance
    "LV": (0.0, 7.0),    # Level
    "AO": (1.0, 5.0),    # Automation
    "CF": (1.0, 5.0),    # Frequency
    "CN": (1.0, 5.0),    # Amount of Contact
    "CX": (1.0, 5.0),    # Context
    "CXP": (0.0, 100.0), # Context (Categories 1-5, %)
    "CTP": (0.0, 100.0), # Context (Categories 1-3, %)
    "EX": (1.0, 7.0),    # Extent
    "FM": (1.0, 5.0),    # Amount of Freedom
    "FT": (0.0, 100.0),  # Frequency of Task (%)
    "RT": (0.0, 100.0),  # Relevance of Task (%)
    "OJ": (0.0, 100.0),  # On-the-job training (%)
    "PT": (0.0, 100.0),  # On-site / in-plant training (%)
    "RL": (0.0, 100.0),  # Required level of education (%)
    "RW": (0.0, 100.0),  # Related work experience (%)
}

# ---------------------------------------------------------------------------
# Standard Column Renaming Maps (Raw -> Clean snake_case)
# ---------------------------------------------------------------------------
ONET_COLUMN_RENAME_MAP: Dict[str, str] = {
    "O*NET-SOC Code": "soc_code",
    "Title": "title",
    "Description": "description",
    "Element ID": "element_id",
    "Element Name": "element_name",
    "Scale ID": "scale_id",
    "Scale Name": "scale_name",
    "Data Value": "data_value",
    "N": "sample_size",
    "Standard Error": "standard_error",
    "Lower CI Bound": "lower_ci_bound",
    "Upper CI Bound": "upper_ci_bound",
    "Recommend Suppress": "recommend_suppress",
    "Not Relevant": "not_relevant",
    "Date": "date",
    "Domain Source": "domain_source",
    "Example": "example",
    "Commodity Code": "commodity_code",
    "Commodity Title": "commodity_title",
    "Hot Technology": "hot_technology",
    "In Demand": "in_demand",
    "Task ID": "task_id",
    "Task": "task",
    "Task Type": "task_type",
    "Category": "category",
    "Category Description": "category_description",
}

# ---------------------------------------------------------------------------
# Required Raw Columns for Ingestion Validation
# ---------------------------------------------------------------------------
OCCUPATIONS_REQUIRED_COLS: List[str] = ["O*NET-SOC Code", "Title"]

RATINGS_REQUIRED_COLS: List[str] = [
    "O*NET-SOC Code",
    "Element ID",
    "Scale ID",
    "Data Value",
]

TECH_SKILLS_REQUIRED_COLS: List[str] = [
    "O*NET-SOC Code",
    "Example",
    "Commodity Code",
]

TASK_RATINGS_REQUIRED_COLS: List[str] = [
    "O*NET-SOC Code",
    "Task ID",
    "Scale ID",
    "Data Value",
]

# ---------------------------------------------------------------------------
# Non-Circular Feature Blacklist
# ---------------------------------------------------------------------------
# Features MUST be structural attributes of the occupation (O*NET taxonomy).
# Any future outcome label, synthetic outcome formula, or circular indicator is strictly blacklisted.
CIRCULAR_FEATURE_BLACKLIST: List[str] = [
    "displacement_occurred",
    "chance_of_automation_onet",
    "displacement_stage",
    "target",
    "label",
    "synthetic_label",
    "is_displaced",
    "ai_impact_target",
]

# SOC Code regular expression pattern: e.g. "11-1011.00", "15-1252.00"
SOC_CODE_REGEX = re.compile(r"^\d{2}-\d{4}\.\d{2}$")


# ---------------------------------------------------------------------------
# Pydantic Validation Schemas (DS-018)
# ---------------------------------------------------------------------------
class OccupationRecordSchema(BaseModel):
    """Schema validating cleaned occupation records."""

    soc_code: str = Field(..., description="Standard 8-digit O*NET-SOC code")
    title: str = Field(..., min_length=1, description="Official occupational title")

    @field_validator("soc_code")
    @classmethod
    def validate_soc_code_format(cls, v: str) -> str:
        if not SOC_CODE_REGEX.match(v.strip()):
            raise ValueError(f"Invalid SOC code format: '{v}'. Expected format XX-XXXX.XX")
        return v.strip()


class RatingRecordSchema(BaseModel):
    """Schema validating cleaned rating entries (Skills, Abilities, Activities)."""

    soc_code: str
    element_id: str
    scale_id: str
    data_value: float
    normalized_score: float = Field(..., ge=0.0, le=100.0)

    @field_validator("soc_code")
    @classmethod
    def validate_soc_code_format(cls, v: str) -> str:
        if not SOC_CODE_REGEX.match(v.strip()):
            raise ValueError(f"Invalid SOC code format: '{v}'")
        return v.strip()


class OccupationFeatureSchema(BaseModel):
    """Schema validating final aggregated occupation feature records."""

    soc_code: str
    title: str
    cognitive_skills_score: float = Field(..., ge=0.0, le=100.0)
    technical_skills_score: float = Field(..., ge=0.0, le=100.0)
    social_skills_score: float = Field(..., ge=0.0, le=100.0)
    resource_mgmt_skills_score: float = Field(..., ge=0.0, le=100.0)
    complex_problem_solving_score: float = Field(..., ge=0.0, le=100.0)
    cognitive_abilities_score: float = Field(..., ge=0.0, le=100.0)
    physical_abilities_score: float = Field(..., ge=0.0, le=100.0)
    info_input_activities_score: float = Field(..., ge=0.0, le=100.0)
    mental_process_activities_score: float = Field(..., ge=0.0, le=100.0)
    work_output_activities_score: float = Field(..., ge=0.0, le=100.0)
    interaction_activities_score: float = Field(..., ge=0.0, le=100.0)
    routine_automation_exposure_proxy: float = Field(..., ge=0.0, le=100.0)
    tech_skills_count: int = Field(..., ge=0)
    hot_tech_count: int = Field(..., ge=0)
    in_demand_tech_count: int = Field(..., ge=0)

    @field_validator("soc_code")
    @classmethod
    def validate_soc_code_format(cls, v: str) -> str:
        if not SOC_CODE_REGEX.match(v.strip()):
            raise ValueError(f"Invalid SOC code format: '{v}'")
        return v.strip()
