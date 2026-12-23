"""Data processing pipeline package for dataset_datascience.

Modules:
    - config: Paths, scale definitions, schema models.
    - ingest: Pure raw data ingestion functions with column checks and logging.
    - clean: Pure data cleaners, scale normalizers, and parquet writers.
    - features: Feature extraction and aggregation builders.
    - schemas: Schema validation rules, range checks, and non-circular assertions.
"""

from src.pipeline.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SCALE_BOUNDS,
    OccupationFeatureSchema,
    OccupationRecordSchema,
    RatingRecordSchema,
)
from src.pipeline.ingest import (
    load_raw_csv,
    load_occupations,
    load_skills,
    load_abilities,
    load_knowledge,
    load_work_activities,
    load_technology_skills,
    load_task_ratings,
    load_kaggle_dataset,
)
from src.pipeline.clean import (
    clean_na_strings,
    standardize_column_names,
    normalize_scale_scores,
    clean_onet_occupations,
    clean_onet_ratings,
    clean_technology_skills,
    clean_task_ratings,
    clean_kaggle_table,
    write_parquet,
)
from src.pipeline.features import (
    extract_skill_features,
    extract_ability_features,
    extract_work_activity_features,
    extract_technology_skill_features,
    extract_task_features,
    build_occupation_feature_matrix,
)
from src.pipeline.schemas import (
    validate_unique_keys,
    validate_score_ranges,
    validate_soc_code_format,
    validate_non_circular_features,
    validate_pydantic_schema,
)

__all__ = [
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "SCALE_BOUNDS",
    "OccupationFeatureSchema",
    "OccupationRecordSchema",
    "RatingRecordSchema",
    "load_raw_csv",
    "load_occupations",
    "load_skills",
    "load_abilities",
    "load_knowledge",
    "load_work_activities",
    "load_technology_skills",
    "load_task_ratings",
    "load_kaggle_dataset",
    "clean_na_strings",
    "standardize_column_names",
    "normalize_scale_scores",
    "clean_onet_occupations",
    "clean_onet_ratings",
    "clean_technology_skills",
    "clean_task_ratings",
    "clean_kaggle_table",
    "write_parquet",
    "extract_skill_features",
    "extract_ability_features",
    "extract_work_activity_features",
    "extract_technology_skill_features",
    "extract_task_features",
    "build_occupation_feature_matrix",
    "validate_unique_keys",
    "validate_score_ranges",
    "validate_soc_code_format",
    "validate_non_circular_features",
    "validate_pydantic_schema",
]
