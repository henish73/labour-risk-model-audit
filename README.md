# Labour risk model audit

I built three models that predict who loses a job to AI. The data is made up: 5,000 invented people with real occupation titles. A script wrote the answer column from the other columns, so the models could only learn that script.

One hand written rule, taken from the script, scores higher than the models. Nothing here says anything about real jobs.

| Method | Accuracy on the 1,000 row test split |
|:--|--:|
| Always guess "keeps the job" | 79.8% |
| Logistic regression | 92.0% |
| XGBoost | 94.3% |
| Random forest | 95.8% |
| Neural net (inputs not scaled) | 79.8% |
| XGBoost, random forest and neural net together | 94.9% |
| The hidden rule, with no model | 96.4% |

The scores depend on the library versions in `requirements.txt`. Newer versions of XGBoost and scikit-learn load the saved models differently and give different scores.

## What went wrong

The target is a noisy threshold on a formula of a few columns. The neural net got salary and small scores on very different scales, so it learned to give the same answer for everyone, and it still carried 28% of the ensemble weight. The training script also multiplied the XGBoost accuracy by 1.15 before it set the weights, which has no good reason. Of the 65 columns, 45 are random noise.

## Run it

Python 3.11.

```bash
pip install -r requirements-dev.txt
python analysis/rule_baseline.py
pytest -q tests
```

The API and the demo page:

```bash
cd prototype/backend
python -m uvicorn main:app --port 8000
# second terminal
cd prototype/frontend
npm install --legacy-peer-deps
npm run dev
```

## What is here

| Folder | Contents |
|:--|:--|
| `analysis/` | The rule and model comparison |
| `src/pipeline/` | Cleaning and checks for the O*NET occupation tables |
| `scripts/` | The script that makes the data |
| `prototype/` | FastAPI service, saved models, React page |
| `tests/` | 39 tests |
| `data/` | The made up table and the O*NET tables |

The saved models are pickle files. Only load pickle files you trust.

## Licence

MIT for the code, see `LICENSE`. Data licences are in `data/README.md`.
