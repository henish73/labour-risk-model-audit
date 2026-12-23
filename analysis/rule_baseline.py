"""Score the data generator's own rule, with no machine learning, on the ensemble's test split.

The label is (risk_score * uniform(0.5, 1.5)) > 0.45, so the best possible guess is
"displaced" when the chance of that is above one half, which is when risk_score > 0.45.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA = Path(__file__).resolve().parents[1] / "data/processed/ai_labor_paradox_ultimate_gist.csv"


def rule_predict(d: pd.DataFrame) -> np.ndarray:
    shield = np.where(d.has_ai_competency == 1, 0.3, 1.0)
    remote = np.where(d.is_remote_eligible == 1, 4.0, 1.0)
    risk = d.theoretical_exposure_pct / 100 * d.task_codifiability_score * remote * shield
    return (risk > 0.45).astype(int).to_numpy()


def main() -> None:
    d = pd.read_csv(DATA)
    y = d.displacement_occurred
    _, test, _, y_test = train_test_split(d, y, test_size=0.2, random_state=2026)
    print(f"rule, test split ({len(test)} rows): {(rule_predict(test) == y_test).mean():.2%}")
    print(f"rule, all {len(d)} rows: {(rule_predict(d) == y).mean():.2%}")
    print(f"majority guess, test split: {(y_test == 0).mean():.2%}")


if __name__ == "__main__":
    main()


def score_saved_models() -> None:
    """Each saved model on the same test rows, and their answers for the demo's default sliders."""
    import joblib

    d = pd.read_csv(DATA)
    _, test = train_test_split(d, test_size=0.2, random_state=2026)
    default = dict(theoretical_exposure_pct=60, annual_salary_usd=100000, education_mismatch_idx=0.3,
                   is_remote_eligible=1, task_codifiability_score=0.6, skill_transferability_score=0.5,
                   org_ai_maturity_stage=3, chance_of_automation_onet=50, resilience_score=4, is_senior=0,
                   skills_python=0, skills_cloud=0, skills_deep_learning=0)
    for name in ("xgb", "rf", "mlp"):
        model = joblib.load(DATA.parents[2] / f"prototype/backend/{name}_model.joblib")
        accuracy = (model.predict(test[list(default)]) == test.displacement_occurred).mean()
        chance = model.predict_proba(pd.DataFrame([default]))[0][1]
        print(f"{name}: test accuracy {accuracy:.2%}, chance for default sliders {chance:.1%}")


def score_ensemble_and_regression() -> None:
    """The weighted three model ensemble and a plain logistic regression on the same test rows."""
    import json

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    d = pd.read_csv(DATA)
    train, test = train_test_split(d, test_size=0.2, random_state=2026)
    backend = DATA.parents[2] / "prototype/backend"
    weights = json.loads((backend / "model_weights.json").read_text())
    models = {n: joblib.load(backend / f"{n}_model.joblib") for n in weights}
    columns = list(models["rf"].feature_names_in_)
    chance = sum(models[n].predict_proba(test[columns])[:, 1] * weights[n] for n in weights)
    print(f"weighted ensemble: test accuracy {((chance > 0.5) == test.displacement_occurred).mean():.2%}")
    logistic = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train[columns], train.displacement_occurred)
    accuracy = (logistic.predict(test[columns]) == test.displacement_occurred).mean()
    print(f"logistic regression: test accuracy {accuracy:.2%}")


score_saved_models()
score_ensemble_and_regression()
