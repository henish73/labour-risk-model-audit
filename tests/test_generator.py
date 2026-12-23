"""Generator tests. The data is SYNTHETIC: these check mechanics, not realism."""
import os

import pandas as pd
import pytest

from main_data_generator import generate_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMMITTED = os.path.join(ROOT, "data", "processed", "ai_labor_paradox_ultimate_gist.csv")


@pytest.fixture(scope="module")
def df(tmp_path_factory):
    out = tmp_path_factory.mktemp("gen") / "a.csv"
    return generate_dataset(300, seed=7, output_path=str(out))


def test_deterministic_with_seed(tmp_path):
    a = generate_dataset(100, seed=1, output_path=str(tmp_path / "a.csv"))
    b = generate_dataset(100, seed=1, output_path=str(tmp_path / "b.csv"))
    c = generate_dataset(100, seed=2, output_path=str(tmp_path / "c.csv"))
    pd.testing.assert_frame_equal(a, b)
    assert not a.equals(c)


def test_schema_and_bounds(df):
    assert df.shape == (300, 65)
    assert df["record_id"].is_unique
    assert not df.isna().any().any()
    assert set(df["displacement_occurred"]) <= {0, 1}
    assert df["soc_code"].str.match(r"^\d\d-\d{4}\.\d\d$").all()
    assert df["task_codifiability_score"].between(0, 1).all()
    assert df["org_ai_maturity_stage"].between(1, 5).all()
    assert 0 < df["displacement_occurred"].mean() < 1


def test_committed_csv_is_valid():
    d = pd.read_csv(COMMITTED, keep_default_na=False)
    assert d.shape == (5000, 65)
    assert d["record_id"].is_unique
    assert set(d["displacement_stage"]) == {"None", "Critical", "Transition"}
