import pytest
from fastapi.testclient import TestClient

import main

PAYLOAD = {
    "theoretical_exposure_pct": 80, "annual_salary_usd": 90000,
    "education_mismatch_idx": 0.4, "is_remote_eligible": 1,
    "task_codifiability_score": 0.8, "skill_transferability_score": 0.3,
    "org_ai_maturity_stage": 4, "chance_of_automation_onet": 70,
    "resilience_score": 3, "is_senior": 0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as c:  # context manager runs the startup model load
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_predict_smoke(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    assert "error" not in r.json(), r.json()


def test_predict_invalid_payload_422(client):
    assert client.post("/predict", json={"is_senior": "x"}).status_code == 422


def test_analyze_gap(client):
    r = client.post("/analyze-gap", json={"soc_code": "13-1031.00", "current_skills": ["Python"]})
    assert r.status_code == 200
    body = r.json()
    assert body["user_competencies"]["skills_python"] == 1.0
    assert "gaps" in body


def test_global_risk_is_static(client):
    assert len(client.get("/global-risk").json()["hotspots"]) == 5
