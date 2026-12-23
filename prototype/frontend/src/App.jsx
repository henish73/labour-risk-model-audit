import { useEffect, useState } from 'react';
import axios from 'axios';
import { API_BASE_URL } from './apiConfig';

// Scores on the same 1,000-row test split (random_state=2026). Source: analysis/rule_baseline.py.
const SCORES = [
  { name: 'Always guess "keeps the job"', value: 79.8, note: 'No model at all', color: '#64748b' },
  { name: 'Logistic regression', value: 92.0, note: 'The simplest model', color: '#38bdf8' },
  { name: 'XGBoost + random forest + neural net', value: 94.9, note: 'What I built first', color: '#a78bfa' },
  { name: 'The hidden rule, one line of code', value: 96.4, note: 'What the data was made from. It reads the AI skills column directly; the models only saw skill flags.', color: '#fbbf24' },
];

const START = { exposure: 60, codifiability: 0.6, remote: 1, aiSkills: 0 };

const riskScore = (s) => (s.exposure / 100) * s.codifiability * (s.remote ? 4 : 1) * (s.aiSkills ? 0.3 : 1);

// The generator marks a row "displaced" when risk x uniform(0.5, 1.5) > 0.45.
const ruleProbability = (s) => {
  const r = riskScore(s);
  return r <= 0 ? 0 : Math.min(1, Math.max(0, 1.5 - 0.45 / r));
};

const card = 'rounded-2xl border border-white/10 bg-slate-900/60 p-5 sm:p-7';

function Slider({ label, value, shown, ...rest }) {
  return (
    <label className="block">
      <span className="flex justify-between text-sm">
        <span>{label}</span>
        <b className="tabular-nums">{shown}</b>
      </span>
      <input type="range" className="mt-2 w-full" value={value} {...rest} />
    </label>
  );
}

function Toggle({ label, checked, onChange }) {
  return (
    <label className="flex items-center gap-3 text-sm">
      <input type="checkbox" className="h-5 w-5" checked={checked} onChange={onChange} />
      {label}
    </label>
  );
}

function Bar({ label, percent, color }) {
  return (
    <div>
      <div className="flex justify-between gap-3 text-sm">
        <span>{label}</span>
        <b className="tabular-nums">{percent === null ? '...' : `${percent.toFixed(1)}%`}</b>
      </div>
      <div className="mt-1 h-3 overflow-hidden rounded-full bg-white/10">
        <div className="h-full rounded-full transition-all duration-500" style={{ width: `${percent ?? 0}%`, background: color }} />
      </div>
    </div>
  );
}

export default function App() {
  const [input, setInput] = useState(START);
  const [model, setModel] = useState(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    const id = setTimeout(async () => {
      try {
        const { data } = await axios.post(`${API_BASE_URL}/predict`, {
          theoretical_exposure_pct: input.exposure,
          task_codifiability_score: input.codifiability,
          is_remote_eligible: input.remote,
          skills_python: input.aiSkills,
          skills_cloud: input.aiSkills,
          skills_deep_learning: 0,
          resilience_score: (1 - input.codifiability) * (input.aiSkills ? 2 : 1) * 10,
          annual_salary_usd: 100000,
          education_mismatch_idx: 0.3,
          skill_transferability_score: 0.5,
          org_ai_maturity_stage: 3,
          chance_of_automation_onet: 50,
          is_senior: 0,
        });
        setModel(data.displacement_probability_pct ?? null);
        setFailed(data.displacement_probability_pct === undefined);
      } catch {
        setModel(null);
        setFailed(true);
      }
    }, 250);
    return () => clearTimeout(id);
  }, [input]);

  const set = (key) => (e) =>
    setInput((s) => ({ ...s, [key]: e.target.type === 'checkbox' ? Number(e.target.checked) : Number(e.target.value) }));

  return (
    <main className="mx-auto max-w-3xl space-y-6 px-4 py-8 font-sans">
      <header>
        <p className="text-sm text-amber-300">A model audit</p>
        <h1 className="mt-1 text-3xl font-black text-white sm:text-4xl">My 95% accurate model had learned nothing</h1>
        <p className="mt-3 text-slate-300">
          I built three models to predict who loses a job to AI, on a data set that a script made up. They scored about
          95%. Then I checked how the script decided who loses the job. The models were copying it.
        </p>
      </header>

      <section className={card} aria-labelledby="h-scores">
        <h2 id="h-scores" className="text-lg font-bold text-white">Four ways to get the answer</h2>
        <p className="mt-1 text-sm text-slate-400">Share of correct answers on the same 1,000 test rows.</p>
        <div className="mt-5 space-y-4">
          {SCORES.map((s) => (
            <div key={s.name}>
              <Bar label={s.name} percent={s.value} color={s.color} />
              <p className="mt-1 text-xs text-slate-500">{s.note}</p>
            </div>
          ))}
        </div>
      </section>

      <section className={card} aria-labelledby="h-rule">
        <h2 id="h-rule" className="text-lg font-bold text-white">The line in the script</h2>
        <pre className="mt-3 overflow-x-auto rounded-xl bg-black/50 p-4 text-sm text-amber-200">
{`risk = exposure x how easy to automate
       x 4 if the job can be remote
       x 0.3 if the person has AI skills
lost_job = risk x random(0.5 to 1.5) > 0.45`}
        </pre>
      </section>

      <section className={card} aria-labelledby="h-try">
        <h2 id="h-try" className="text-lg font-bold text-white">Try it: the model follows the rule</h2>
        <div className="mt-4 grid gap-5 sm:grid-cols-2">
          <Slider label="Exposure to AI" min="0" max="100" step="5" value={input.exposure} shown={`${input.exposure}%`} onChange={set('exposure')} />
          <Slider label="Easy to automate" min="0" max="1" step="0.05" value={input.codifiability} shown={input.codifiability.toFixed(2)} onChange={set('codifiability')} />
          <Toggle label="Job can be remote" checked={!!input.remote} onChange={set('remote')} />
          <Toggle label="Has AI skills" checked={!!input.aiSkills} onChange={set('aiSkills')} />
        </div>
        <div className="mt-6 space-y-4" aria-live="polite">
          <Bar label="Chance from the one line rule" percent={ruleProbability(input) * 100} color="#fbbf24" />
          <Bar label="Chance from the three models, averaged" percent={model} color="#a78bfa" />
          <p className="text-sm text-slate-400">
            The average sits lower than the rule because one of the three, the neural net, never learned anything. I did
            not scale the salary column, so it always says the person keeps the job, and it pulls the average down.
          </p>
        </div>
        {failed && <p className="mt-3 text-sm text-rose-300">The model service did not answer. The rule still works.</p>}
      </section>

      <section className={card} aria-labelledby="h-learn">
        <h2 id="h-learn" className="text-lg font-bold text-white">What I do now before trusting a score</h2>
        <p className="mt-3 text-slate-300">
          I write down the score of the laziest guess first. I fit one simple model before a complex one. I trace where the
          label comes from, and if it is calculated from the inputs, I say the score means nothing about the real world.
        </p>
        <p className="mt-3 text-sm text-slate-500">
          Occupation names come from O*NET. Every person in the data is invented. Nothing here predicts a real job.
        </p>
      </section>
    </main>
  );
}
