"""Feature engineering and aggregation module for occupational characteristics.

Module: src.pipeline.features
Checklist: DS-014, DS-015, DS-018
"""

from __future__ import annotations

import logging
from typing import Optional
import numpy as np
import pandas as pd

from src.pipeline.config import CIRCULAR_FEATURE_BLACKLIST

logger = logging.getLogger("pipeline.features")
logger.propagate = False
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter("[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Feature Extraction Helpers
# ---------------------------------------------------------------------------
def extract_skill_features(cleaned_skills: pd.DataFrame) -> pd.DataFrame:
    """Extract aggregated skill family scores per occupation from cleaned O*NET Skills.

    Aggregates Content Model categories (using normalized_score):
        - Basic / Cognitive Skills (2.A.*): `cognitive_skills_score`
        - Social Skills (2.B.1.*): `social_skills_score`
        - Complex Problem Solving (2.B.2.*): `complex_problem_solving_score`
        - Technical Skills (2.B.3.*): `technical_skills_score`
        - Systems Skills (2.B.4.*): `systems_skills_score`
        - Resource Management Skills (2.B.5.*): `resource_mgmt_skills_score`

    Returns:
        pd.DataFrame indexed by `soc_code`.
    """
    logger.info("extract_skill_features: processing %d skill rating rows", len(cleaned_skills))
    df = cleaned_skills.copy()

    # Use normalized score if present; fallback to data_value
    score_col = "normalized_score" if "normalized_score" in df.columns else "data_value"

    # Define content model element prefixes
    prefixes = {
        "cognitive_skills_score": ("2.A.",),
        "social_skills_score": ("2.B.1.",),
        "complex_problem_solving_score": ("2.B.2.",),
        "technical_skills_score": ("2.B.3.",),
        "systems_skills_score": ("2.B.4.",),
        "resource_mgmt_skills_score": ("2.B.5.",),
    }

    results: dict[str, pd.Series] = {}
    soc_grouped = df.groupby("soc_code")

    # Overall skills score
    results["overall_skills_score"] = soc_grouped[score_col].mean().round(2)

    for feature_name, prefix_tuple in prefixes.items():
        mask = df["element_id"].str.startswith(prefix_tuple, na=False)
        sub_df = df[mask]
        if not sub_df.empty:
            results[feature_name] = sub_df.groupby("soc_code")[score_col].mean().round(2)
        else:
            results[feature_name] = pd.Series(dtype=float)

    feat_df = pd.DataFrame(results).fillna(0.0)
    logger.info("extract_skill_features: aggregated skill features for %d occupations", len(feat_df))
    return feat_df


def extract_ability_features(cleaned_abilities: pd.DataFrame) -> pd.DataFrame:
    """Extract aggregated ability dimension scores per occupation from cleaned O*NET Abilities.

    Aggregates Content Model categories (using normalized_score):
        - Cognitive Abilities (1.A.1.*): `cognitive_abilities_score`
        - Psychomotor Abilities (1.A.2.*): `psychomotor_abilities_score`
        - Physical Abilities (1.A.3.*): `physical_abilities_score`
        - Sensory Abilities (1.A.4.*): `sensory_abilities_score`

    Returns:
        pd.DataFrame indexed by `soc_code`.
    """
    logger.info("extract_ability_features: processing %d ability rating rows", len(cleaned_abilities))
    df = cleaned_abilities.copy()
    score_col = "normalized_score" if "normalized_score" in df.columns else "data_value"

    prefixes = {
        "cognitive_abilities_score": ("1.A.1.",),
        "psychomotor_abilities_score": ("1.A.2.",),
        "physical_abilities_score": ("1.A.3.",),
        "sensory_abilities_score": ("1.A.4.",),
    }

    results: dict[str, pd.Series] = {}
    soc_grouped = df.groupby("soc_code")
    results["overall_abilities_score"] = soc_grouped[score_col].mean().round(2)

    for feature_name, prefix_tuple in prefixes.items():
        mask = df["element_id"].str.startswith(prefix_tuple, na=False)
        sub_df = df[mask]
        if not sub_df.empty:
            results[feature_name] = sub_df.groupby("soc_code")[score_col].mean().round(2)
        else:
            results[feature_name] = pd.Series(dtype=float)

    feat_df = pd.DataFrame(results).fillna(0.0)
    logger.info("extract_ability_features: aggregated ability features for %d occupations", len(feat_df))
    return feat_df


def extract_work_activity_features(cleaned_activities: pd.DataFrame) -> pd.DataFrame:
    """Extract generalized work activity scores and construct an empirical exposure proxy.

    Aggregates Content Model categories:
        - Information Input (4.A.1.*): `info_input_activities_score`
        - Mental Processes (4.A.2.*): `mental_process_activities_score`
        - Work Output (4.A.3.*): `work_output_activities_score`
        - Interacting With Others (4.A.4.*): `interaction_activities_score`

    Exposure Proxy:
        `routine_automation_exposure_proxy`:
        Derived from the structural task framework (Autor, Levy & Murnane 2003; Frey & Osborne 2017).
        Calculated as the normalized balance between routine structured task outputs vs
        non-routine interpersonal interaction and high-order mental processes:
            balance = (work_output + info_input) / 2.0 - (interaction + mental_processes) / 2.0
            proxy = clip(balance + 50.0, 0.0, 100.0)
        Crucially, this is an empirical occupational taxonomy proxy and NOT derived from any model target.

    Returns:
        pd.DataFrame indexed by `soc_code`.
    """
    logger.info("extract_work_activity_features: processing %d work activity rows", len(cleaned_activities))
    df = cleaned_activities.copy()
    score_col = "normalized_score" if "normalized_score" in df.columns else "data_value"

    prefixes = {
        "info_input_activities_score": ("4.A.1.",),
        "mental_process_activities_score": ("4.A.2.",),
        "work_output_activities_score": ("4.A.3.",),
        "interaction_activities_score": ("4.A.4.",),
    }

    results: dict[str, pd.Series] = {}
    soc_grouped = df.groupby("soc_code")
    results["overall_activities_score"] = soc_grouped[score_col].mean().round(2)

    for feature_name, prefix_tuple in prefixes.items():
        mask = df["element_id"].str.startswith(prefix_tuple, na=False)
        sub_df = df[mask]
        if not sub_df.empty:
            results[feature_name] = sub_df.groupby("soc_code")[score_col].mean().round(2)
        else:
            results[feature_name] = pd.Series(dtype=float)

    feat_df = pd.DataFrame(results).fillna(0.0)

    # Compute empirical routine automation exposure proxy
    work_out = feat_df.get("work_output_activities_score", pd.Series(0.0, index=feat_df.index))
    info_in = feat_df.get("info_input_activities_score", pd.Series(0.0, index=feat_df.index))
    interaction = feat_df.get("interaction_activities_score", pd.Series(0.0, index=feat_df.index))
    mental = feat_df.get("mental_process_activities_score", pd.Series(0.0, index=feat_df.index))

    routine_component = (work_out + info_in) / 2.0
    non_routine_component = (interaction + mental) / 2.0
    exposure_proxy = (routine_component - non_routine_component + 50.0).clip(lower=0.0, upper=100.0).round(2)

    feat_df["routine_automation_exposure_proxy"] = exposure_proxy
    logger.info(
        "extract_work_activity_features: aggregated activity features and exposure proxy for %d occupations",
        len(feat_df),
    )
    return feat_df


def extract_technology_skill_features(cleaned_tech: pd.DataFrame) -> pd.DataFrame:
    """Extract technology skill counts and technology specialization flags per occupation.

    Features:
        - `tech_skills_count`: Total distinct software tools mapped to the occupation.
        - `hot_tech_count`: Count of software tools designated as 'Hot Technology'.
        - `in_demand_tech_count`: Count of software tools designated as 'In Demand'.
        - `has_python`: 1 if Python is listed in tech skills, else 0.
        - `has_sql`: 1 if SQL is listed in tech skills, else 0.
        - `has_cloud`: 1 if Cloud/AWS/Azure/GCP is listed, else 0.
        - `has_ai_ml`: 1 if AI/ML framework (TensorFlow, PyTorch, Scikit-learn, etc.) is listed, else 0.

    Returns:
        pd.DataFrame indexed by `soc_code`.
    """
    logger.info("extract_technology_skill_features: processing %d tech skill rows", len(cleaned_tech))
    df = cleaned_tech.copy()

    records = []
    for soc, group in df.groupby("soc_code"):
        examples = group["example"].astype(str).str.lower().tolist()
        examples_str = " ".join(examples)

        hot_count = int(group["hot_technology"].sum()) if "hot_technology" in group.columns else 0
        in_demand_count = int(group["in_demand"].sum()) if "in_demand" in group.columns else 0

        has_python = int(any("python" in ex for ex in examples))
        has_sql = int(any("sql" in ex for ex in examples))
        has_cloud = int(any(c in examples_str for c in ["cloud", "aws", "azure", "google cloud", "gcp"]))
        has_ai_ml = int(any(m in examples_str for m in ["tensorflow", "pytorch", "scikit", "machine learning", "keras"]))

        records.append({
            "soc_code": soc,
            "tech_skills_count": len(group),
            "hot_tech_count": hot_count,
            "in_demand_tech_count": in_demand_count,
            "has_python": has_python,
            "has_sql": has_sql,
            "has_cloud": has_cloud,
            "has_ai_ml": has_ai_ml,
        })

    feat_df = pd.DataFrame(records).set_index("soc_code") if records else pd.DataFrame(columns=[
        "tech_skills_count", "hot_tech_count", "in_demand_tech_count", "has_python", "has_sql", "has_cloud", "has_ai_ml"
    ])
    logger.info("extract_technology_skill_features: aggregated tech features for %d occupations", len(feat_df))
    return feat_df


def extract_task_features(cleaned_tasks: pd.DataFrame) -> pd.DataFrame:
    """Extract occupational task frequency and task count metrics.

    Features:
        - `task_count`: Total distinct tasks recorded for the occupation.
        - `mean_task_relevance`: Mean relevance/importance score across occupational tasks.

    Returns:
        pd.DataFrame indexed by `soc_code`.
    """
    logger.info("extract_task_features: processing %d task rating rows", len(cleaned_tasks))
    df = cleaned_tasks.copy()
    score_col = "normalized_score" if "normalized_score" in df.columns else "data_value"

    records = []
    for soc, group in df.groupby("soc_code"):
        unique_tasks = group["task_id"].nunique() if "task_id" in group.columns else len(group)
        mean_score = group[score_col].mean() if score_col in group.columns else 0.0

        records.append({
            "soc_code": soc,
            "task_count": int(unique_tasks),
            "mean_task_relevance": round(float(mean_score), 2),
        })

    feat_df = pd.DataFrame(records).set_index("soc_code") if records else pd.DataFrame(columns=["task_count", "mean_task_relevance"])
    logger.info("extract_task_features: aggregated task features for %d occupations", len(feat_df))
    return feat_df


# ---------------------------------------------------------------------------
# Master Feature Matrix Builder
# ---------------------------------------------------------------------------
def build_occupation_feature_matrix(
    occupations_df: pd.DataFrame,
    skills_df: pd.DataFrame,
    abilities_df: pd.DataFrame,
    activities_df: pd.DataFrame,
    tech_skills_df: pd.DataFrame,
    tasks_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build canonical occupation feature matrix by joining all extracted feature sets.

    Guarantees:
        - Exactly one row per valid base occupation.
        - Preserves base occupational identifier `soc_code` and `title`.
        - Fills missing numeric features with appropriate defaults (0.0 or 0).
        - Pure function: does not modify input DataFrames.
        - Verifies non-circularity (no circular labels or future targets included).
        - Detailed row-count logging at every join step.
    """
    logger.info("build_occupation_feature_matrix: starting join with %d base occupations", len(occupations_df))

    # Validate that none of the inputs contain circular targets or blacklisted labels
    inputs_to_check = [occupations_df, skills_df, abilities_df, activities_df, tech_skills_df]
    if tasks_df is not None:
        inputs_to_check.append(tasks_df)

    for input_df in inputs_to_check:
        if input_df is not None:
            for col in input_df.columns:
                if col.lower() in CIRCULAR_FEATURE_BLACKLIST:
                    raise ValueError(f"Circular feature detected in input: '{col}'")

    base = occupations_df[["soc_code", "title"]].copy().drop_duplicates(subset=["soc_code"]).set_index("soc_code")

    # 1. Skill features
    skills_features = extract_skill_features(skills_df)
    matrix = base.join(skills_features, how="left")
    logger.info("Joined skills: %d rows, %d columns", len(matrix), matrix.shape[1])

    # 2. Ability features
    abilities_features = extract_ability_features(abilities_df)
    matrix = matrix.join(abilities_features, how="left")
    logger.info("Joined abilities: %d rows, %d columns", len(matrix), matrix.shape[1])

    # 3. Work Activity features
    activities_features = extract_work_activity_features(activities_df)
    matrix = matrix.join(activities_features, how="left")
    logger.info("Joined work activities: %d rows, %d columns", len(matrix), matrix.shape[1])

    # 4. Tech skill features
    tech_features = extract_technology_skill_features(tech_skills_df)
    matrix = matrix.join(tech_features, how="left")
    logger.info("Joined tech skills: %d rows, %d columns", len(matrix), matrix.shape[1])

    # 5. Task features (optional)
    if tasks_df is not None and not tasks_df.empty:
        task_features = extract_task_features(tasks_df)
        matrix = matrix.join(task_features, how="left")
        logger.info("Joined task ratings: %d rows, %d columns", len(matrix), matrix.shape[1])

    # Fill NaN values for occupations that had no matching ratings with 0.0
    num_cols = matrix.select_dtypes(include=[np.number]).columns
    matrix[num_cols] = matrix[num_cols].fillna(0.0)

    # Cast integer columns
    int_cols = ["tech_skills_count", "hot_tech_count", "in_demand_tech_count", "has_python", "has_sql", "has_cloud", "has_ai_ml"]
    for c in int_cols:
        if c in matrix.columns:
            matrix[c] = matrix[c].astype(int)

    matrix = matrix.reset_index()

    # Non-circular feature assertion
    for col in matrix.columns:
        if col.lower() in CIRCULAR_FEATURE_BLACKLIST:
            raise ValueError(f"Circular feature detected in feature matrix: '{col}'")

    logger.info(
        "build_occupation_feature_matrix: completed matrix with %d occupations and %d features",
        len(matrix),
        matrix.shape[1],
    )
    return matrix
