"""Unit tests for feature engineering, proxy construction, and matrix building.

Module: tests.test_features
"""

import pandas as pd
import pytest

from src.pipeline.features import (
    build_occupation_feature_matrix,
    extract_ability_features,
    extract_skill_features,
    extract_task_features,
    extract_technology_skill_features,
    extract_work_activity_features,
)


@pytest.fixture
def sample_clean_tables():
    """Create lightweight sample cleaned DataFrames mimicking O*NET tables."""
    soc_code = "15-1252.00"

    occupations = pd.DataFrame({
        "soc_code": [soc_code],
        "title": ["Software Developers"],
        "description": ["Develop software"],
    })

    skills = pd.DataFrame({
        "soc_code": [soc_code] * 6,
        "element_id": [
            "2.A.1.a",  # Cognitive/Basic
            "2.B.1.a",  # Social
            "2.B.2.i",  # Complex Problem Solving
            "2.B.3.e",  # Technical (Programming)
            "2.B.4.a",  # Systems
            "2.B.5.a",  # Resource Management
        ],
        "normalized_score": [80.0, 70.0, 85.0, 95.0, 75.0, 60.0],
    })

    abilities = pd.DataFrame({
        "soc_code": [soc_code] * 4,
        "element_id": ["1.A.1.a", "1.A.2.a", "1.A.3.a", "1.A.4.a"],
        "normalized_score": [90.0, 40.0, 30.0, 50.0],
    })

    activities = pd.DataFrame({
        "soc_code": [soc_code] * 4,
        "element_id": ["4.A.1.a", "4.A.2.a", "4.A.3.a", "4.A.4.a"],
        "normalized_score": [85.0, 90.0, 70.0, 65.0],
    })

    tech = pd.DataFrame({
        "soc_code": [soc_code] * 3,
        "example": ["Python", "SQL", "Docker"],
        "hot_technology": [True, True, False],
        "in_demand": [True, False, False],
    })

    tasks = pd.DataFrame({
        "soc_code": [soc_code] * 2,
        "task_id": [101, 102],
        "normalized_score": [80.0, 90.0],
    })

    return {
        "occupations": occupations,
        "skills": skills,
        "abilities": abilities,
        "activities": activities,
        "tech": tech,
        "tasks": tasks,
    }


def test_extract_skill_features(sample_clean_tables):
    """Verify skill feature aggregation by element prefix."""
    feat = extract_skill_features(sample_clean_tables["skills"])
    assert "15-1252.00" in feat.index
    row = feat.loc["15-1252.00"]

    assert row["cognitive_skills_score"] == 80.0
    assert row["social_skills_score"] == 70.0
    assert row["complex_problem_solving_score"] == 85.0
    assert row["technical_skills_score"] == 95.0
    assert row["systems_skills_score"] == 75.0
    assert row["resource_mgmt_skills_score"] == 60.0


def test_extract_ability_features(sample_clean_tables):
    """Verify ability feature aggregation by dimension."""
    feat = extract_ability_features(sample_clean_tables["abilities"])
    assert "15-1252.00" in feat.index
    row = feat.loc["15-1252.00"]

    assert row["cognitive_abilities_score"] == 90.0
    assert row["psychomotor_abilities_score"] == 40.0
    assert row["physical_abilities_score"] == 30.0
    assert row["sensory_abilities_score"] == 50.0


def test_extract_work_activity_features_and_proxy(sample_clean_tables):
    """Verify work activity aggregation and non-circular routine exposure proxy."""
    feat = extract_work_activity_features(sample_clean_tables["activities"])
    assert "15-1252.00" in feat.index
    row = feat.loc["15-1252.00"]

    assert row["info_input_activities_score"] == 85.0
    assert row["mental_process_activities_score"] == 90.0
    assert row["work_output_activities_score"] == 70.0
    assert row["interaction_activities_score"] == 65.0

    # Test formula: routine = (70 + 85)/2 = 77.5; non_routine = (65 + 90)/2 = 77.5
    # balance = 77.5 - 77.5 = 0; proxy = 0 + 50 = 50.0
    assert row["routine_automation_exposure_proxy"] == pytest.approx(50.0)


def test_extract_technology_skill_features(sample_clean_tables):
    """Verify tech skill counting and specific software flags."""
    feat = extract_technology_skill_features(sample_clean_tables["tech"])
    assert "15-1252.00" in feat.index
    row = feat.loc["15-1252.00"]

    assert row["tech_skills_count"] == 3
    assert row["hot_tech_count"] == 2
    assert row["in_demand_tech_count"] == 1
    assert row["has_python"] == 1
    assert row["has_sql"] == 1


def test_extract_task_features(sample_clean_tables):
    """Verify task count and mean relevance aggregation."""
    feat = extract_task_features(sample_clean_tables["tasks"])
    assert "15-1252.00" in feat.index
    row = feat.loc["15-1252.00"]

    assert row["task_count"] == 2
    assert row["mean_task_relevance"] == 85.0


def test_build_occupation_feature_matrix(sample_clean_tables):
    """Verify end-to-end matrix construction and circular feature prohibition."""
    matrix = build_occupation_feature_matrix(
        occupations_df=sample_clean_tables["occupations"],
        skills_df=sample_clean_tables["skills"],
        abilities_df=sample_clean_tables["abilities"],
        activities_df=sample_clean_tables["activities"],
        tech_skills_df=sample_clean_tables["tech"],
        tasks_df=sample_clean_tables["tasks"],
    )

    assert len(matrix) == 1
    assert matrix["soc_code"].iloc[0] == "15-1252.00"
    assert matrix["title"].iloc[0] == "Software Developers"
    assert matrix["technical_skills_score"].iloc[0] == 95.0
    assert matrix["has_python"].iloc[0] == 1


def test_circular_feature_prohibition(sample_clean_tables):
    """Verify that attempting to include a blacklisted label triggers an error."""
    bad_occupations = sample_clean_tables["occupations"].copy()
    bad_occupations["displacement_occurred"] = 1  # Blacklisted circular target

    with pytest.raises(ValueError, match="Circular feature detected"):
        build_occupation_feature_matrix(
            occupations_df=bad_occupations,
            skills_df=sample_clean_tables["skills"],
            abilities_df=sample_clean_tables["abilities"],
            activities_df=sample_clean_tables["activities"],
            tech_skills_df=sample_clean_tables["tech"],
        )
