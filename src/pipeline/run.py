"""Executable runner for the end-to-end data pipeline.

Usage:
    python -m src.pipeline.run

Checklist: DS-014, DS-015, DS-018
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, OccupationFeatureSchema
from src.pipeline.ingest import (
    load_abilities,
    load_kaggle_dataset,
    load_knowledge,
    load_occupations,
    load_skills,
    load_task_ratings,
    load_technology_skills,
    load_work_activities,
)
from src.pipeline.clean import (
    clean_kaggle_table,
    clean_onet_occupations,
    clean_onet_ratings,
    clean_task_ratings,
    clean_technology_skills,
    write_parquet,
)
from src.pipeline.features import build_occupation_feature_matrix
from src.pipeline.schemas import (
    validate_non_circular_features,
    validate_pydantic_schema,
    validate_score_ranges,
    validate_soc_code_format,
    validate_unique_keys,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
)
logger = logging.getLogger("pipeline.run")


def run_pipeline(raw_dir: Path = RAW_DATA_DIR, output_dir: Path = PROCESSED_DATA_DIR) -> dict[str, Path]:
    """Execute the complete data pipeline and return paths to generated parquet artifacts."""
    logger.info("=== Starting Data Pipeline Run ===")
    logger.info("Raw input directory: %s", raw_dir)
    logger.info("Processed output directory: %s", output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. Ingest and Clean Base Occupations
    logger.info("Step 1: Ingesting and cleaning O*NET Occupations...")
    raw_occ = load_occupations(raw_dir)
    clean_occ = clean_onet_occupations(raw_occ)
    validate_unique_keys(clean_occ, ["soc_code"])
    validate_soc_code_format(clean_occ, "soc_code")
    artifacts["occupations"] = write_parquet(clean_occ, output_dir / "onet_occupations.parquet")

    # 2. Ingest and Clean Skills
    logger.info("Step 2: Ingesting and cleaning Skills ratings...")
    raw_skills = load_skills(raw_dir)
    clean_skills = clean_onet_ratings(raw_skills, table_name="Skills", filter_suppressed=True)
    validate_unique_keys(clean_skills, ["soc_code", "element_id", "scale_id"])
    validate_score_ranges(clean_skills, ["normalized_score"], min_val=0.0, max_val=100.0)
    artifacts["skills"] = write_parquet(clean_skills, output_dir / "onet_skills.parquet")

    # 3. Ingest and Clean Abilities
    logger.info("Step 3: Ingesting and cleaning Abilities ratings...")
    raw_abilities = load_abilities(raw_dir)
    clean_abilities = clean_onet_ratings(raw_abilities, table_name="Abilities", filter_suppressed=True)
    validate_unique_keys(clean_abilities, ["soc_code", "element_id", "scale_id"])
    validate_score_ranges(clean_abilities, ["normalized_score"], min_val=0.0, max_val=100.0)
    artifacts["abilities"] = write_parquet(clean_abilities, output_dir / "onet_abilities.parquet")

    # 4. Ingest and Clean Knowledge
    logger.info("Step 4: Ingesting and cleaning Knowledge ratings...")
    raw_knowledge = load_knowledge(raw_dir)
    clean_knowledge = clean_onet_ratings(raw_knowledge, table_name="Knowledge", filter_suppressed=True)
    validate_unique_keys(clean_knowledge, ["soc_code", "element_id", "scale_id"])
    artifacts["knowledge"] = write_parquet(clean_knowledge, output_dir / "onet_knowledge.parquet")

    # 5. Ingest and Clean Work Activities
    logger.info("Step 5: Ingesting and cleaning Work Activities ratings...")
    raw_activities = load_work_activities(raw_dir)
    clean_activities = clean_onet_ratings(raw_activities, table_name="Work Activities", filter_suppressed=True)
    validate_unique_keys(clean_activities, ["soc_code", "element_id", "scale_id"])
    artifacts["work_activities"] = write_parquet(clean_activities, output_dir / "onet_work_activities.parquet")

    # 6. Ingest and Clean Technology Skills
    logger.info("Step 6: Ingesting and cleaning Technology Skills...")
    raw_tech = load_technology_skills(raw_dir)
    clean_tech = clean_technology_skills(raw_tech)
    validate_unique_keys(clean_tech, ["soc_code", "example"])
    artifacts["technology_skills"] = write_parquet(clean_tech, output_dir / "onet_technology_skills.parquet")

    # 7. Ingest and Clean Task Ratings
    logger.info("Step 7: Ingesting and cleaning Task Ratings...")
    raw_tasks = load_task_ratings(raw_dir)
    clean_tasks = clean_task_ratings(raw_tasks, filter_suppressed=True)
    validate_unique_keys(clean_tasks, ["soc_code", "task_id", "scale_id"])
    artifacts["task_ratings"] = write_parquet(clean_tasks, output_dir / "onet_task_ratings.parquet")

    # 8. Clean Kaggle Datasets if present
    logger.info("Step 8: Ingesting and cleaning third-party Kaggle datasets...")
    kaggle_files = [
        "ai_jobs_market_2025_2026.csv",
        "AI_Job_Market_Trends_2026.csv",
        "ai_job_trends_dataset.csv",
    ]
    for kf in kaggle_files:
        k_path = raw_dir / kf
        if k_path.is_file():
            df_k = load_kaggle_dataset(kf, raw_dir=raw_dir)
            df_k_clean = clean_kaggle_table(df_k, dataset_name=kf)
            out_stem = kf.lower().replace(".csv", "")
            artifacts[f"kaggle_{out_stem}"] = write_parquet(df_k_clean, output_dir / f"kaggle_{out_stem}.parquet")

    # 9. Build Occupation Feature Matrix
    logger.info("Step 9: Aggregating structural occupation feature matrix...")
    feature_matrix = build_occupation_feature_matrix(
        occupations_df=clean_occ,
        skills_df=clean_skills,
        abilities_df=clean_abilities,
        activities_df=clean_activities,
        tech_skills_df=clean_tech,
        tasks_df=clean_tasks,
    )

    # 10. Data Validation (DS-018)
    logger.info("Step 10: Running DS-018 Data Quality and Non-Circularity Validations...")
    validate_unique_keys(feature_matrix, ["soc_code"])
    validate_soc_code_format(feature_matrix, "soc_code")
    validate_non_circular_features(feature_matrix)

    score_cols = [
        "cognitive_skills_score",
        "technical_skills_score",
        "social_skills_score",
        "resource_mgmt_skills_score",
        "complex_problem_solving_score",
        "cognitive_abilities_score",
        "physical_abilities_score",
        "info_input_activities_score",
        "mental_process_activities_score",
        "work_output_activities_score",
        "interaction_activities_score",
        "routine_automation_exposure_proxy",
    ]
    validate_score_ranges(feature_matrix, score_cols, min_val=0.0, max_val=100.0)
    validate_pydantic_schema(feature_matrix, OccupationFeatureSchema, sample_size=150)

    # Save feature matrix
    artifacts["occupation_features"] = write_parquet(
        feature_matrix,
        output_dir / "occupation_features.parquet",
    )

    logger.info("=== Pipeline Run Finished Successfully ===")
    for k, v in artifacts.items():
        logger.info("Artifact [%s]: %s", k, v)
    return artifacts


if __name__ == "__main__":
    run_pipeline()
