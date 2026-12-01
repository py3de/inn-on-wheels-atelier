# Atelier: bespoke client intelligence for Inn on Wheels

> **Inn on Wheels is a fictional ultra-luxury car brand.** All data in this project is simulated.

Luxury car makers sell a few thousand cars a year, each with tens of thousands of euros of bespoke
personalisation. That means **small data, very high value per client**, and questions like:
*does inviting a client to a private design office actually make them commission more bespoke work,
or do the biggest spenders simply choose to come?*

Atelier answers questions like that end to end: simulated client world → small-data ML with uncertainty →
causal uplift models → an agentic copilot for client advisors.

| Step | Status |
|---|---|
| 1. Simulated client world with known ground truth | ✅ done |
| 2. Spend prediction with honest uncertainty (Bayesian + conformal) | ✅ done |
| 3. Causal uplift: does a private-office visit *cause* higher spend, and for whom? | ✅ done |
| 4. Client taste from advisor notes (NLP) | ✅ done |
| 5. Advisor Copilot: agentic AI with human-in-the-loop | ✅ done |

## Step 1 headline result

![Naive vs true effect](docs/naive_vs_true_effect.png)

Comparing visitors with non-visitors suggests a private-office visit adds **+28.6%** bespoke value.
The true, planted effect is **+7.6%**. The rest is selection: richer, more engaged clients visit more
*and* spend more anyway. Steps 2–3 must recover the true effect from observed data alone.

## Step 2 results: predicting bespoke spend with honest uncertainty

Three models predict the bespoke value of each new order from point-in-time SQL features (only data
from *before* the order). Train 2022–2024, calibrate 2025 H1, test on the most recent year (1,622 orders).

| Model | RMSLE | MAE (EUR) | 90% conformal coverage |
|---|---|---|---|
| Ridge | 0.391 | 38,347 | 92.5% |
| **LightGBM** | **0.375** | **35,025** | 90.8% |
| Hierarchical Bayes (PyMC) | 0.391 | 38,389 | 92.3% |

![Learning curve](docs/step2_learning_curve.png)

- **With plenty of data, trees win** (~9% lower error). **With little data, they don't:** below ~600 orders
  (a new region, a new model launch) LightGBM's error rises sharply, ~30% worse at 150 orders, while the
  regularised and pooled models stay stable.
- **Honest intervals:** split conformal prediction gives 90% intervals that cover the truth 91–93% of the
  time on unseen data. Per-tier (Mondrian) intervals fix under-coverage for typical clients but become
  unreliable for the top tier, which has only ~100 calibration orders.
- **The Bayesian model** is not more accurate than ridge here (the simulated world has almost no
  region × model interaction to pool). Its value is uncertainty on every effect and results a business user
  can read. Converged cleanly: r-hat ≤ 1.01, ESS ≥ 1,000, 0 divergences, after two fixes: sum-to-zero group
  effects, and centred vs non-centred parameterisation chosen per group.

![Regression vs truth](docs/step2_private_office_regression.png)

**The bridge to step 3:** adjusting for everything the CRM records shrinks the naive private-office effect
from +29% to +11%, but the 90% credible interval (+9% to +14%) **misses the true +8%**. What's left is
confounding by things the CRM can't see. A precise-looking interval around a biased number is the trap
step 3 addresses.

Run: `python -m atelier.step2` (~3 min, or `--quick`), then `notebooks/02_spend_models.ipynb
notebooks/03_causal_uplift.ipynb
notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb`.

## Step 3 results: causal effect, uplift and targeting

**Question:** does a private-office visit *cause* higher bespoke spend, and which clients should advisors invite?
Every method is graded against the hidden truth (+7.9%).

![Effect estimates](docs/step3_effect_estimates.png)

| Method | Effect of a visit | 95% CI covers truth? |
|---|---|---|
| Naive comparison | +27.8% | no |
| Linear regression | +11.4% | no |
| Doubly robust (AIPW), cross-fitted | +10.6% | no (just misses) |
| Double ML (partially linear) | +10.6% | no (just misses) |
| AIPW + hidden wealth & engagement (oracle) | +7.2% | **yes** |
| **Truth** | **+7.9%** | |

- **Causal ML cuts the bias** of the naive comparison by ~85%, and after weighting, visitors and non-visitors
  match on every observed variable (|SMD| < 0.02).
- **But balancing what you see doesn't balance what you don't.** The same AIPW method recovers the truth once
  the two hidden variables are added, so the remaining bias is **missing data, not a weak method**.

![Targeting](docs/step3_targeting.png)

- **Uplift models:** the true effect varies by only ±5% between clients, against ±40% noise in spend.
  Flexible learners (T-, X-learner) mostly fit noise; a **ridge DR-learner ranks clients best** (Spearman 0.47).
  It finds the planted drivers: first-time bespoke buyers benefit more, collectors less.
- **Decision:** inviting the top 20% by **expected extra euros** earns **€5.52M** vs €5.01M for "invite the
  big spenders" (**+10%**) and €2.52M at random (**2.2×**). It reaches 74% of the perfect-knowledge oracle.
  An advisor-ready list is in `reports/step3/invite_list_top20.csv`.
- **Honest limit:** observational data alone is too noisy to *validate* an uplift ranking at this size. In a
  real company, the next step would be a small randomised invitation test.

All estimators (IPW, AIPW, double ML, S/T/X/DR-learners) are implemented from scratch in `src/atelier/causal/`
and unit-tested on synthetic data with known effects.

Run: `python -m atelier.step3` (~2–4 min), then `notebooks/03_causal_uplift.ipynb
notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb`.

## Step 4 results: Client Taste Intelligence

**Question:** taste isn't in the CRM, only in free-text advisor notes. Can we read it safely, and does it help?

1. **Privacy first:** three-layer redaction (phone pattern, spaCy name recogniser, and a context rule such as
   "Spouse + Name") removes personal data before any model sees a note. **< 0.1%** of names or numbers slip through;
   0.5% of notes are over-redacted.
2. **Theme detection, tested on wording never seen in training:**

![Theme detection](docs/step4_theme_detection.png)

   - **TF-IDF memorises phrases** and falls *below chance* on new wording; more labels make it worse.
   - **Embeddings + labels** plateau at ~37%: 24 distinct training phrasings are too narrow.
   - **Zero-shot (no labels at all)** does best: **48%** on unseen wording (chance 17%), 61% on all notes.
3. **Client taste profiles** correlate 0.48 with the true taste. Even perfectly read notes only reach 0.68,
   because most clients have just 1–5 notes.
4. **Does taste improve targeting?** Using only notes written *before* each order: the ranking improves slightly,
   but **not the euros** (€5.47M vs €5.52M, within noise). Perfect note reading would add **+€0.24M (+4%)**,
   a measurable business case for a better note reader (an LLM, step 5).
5. **Advisor briefs:** for each invited client, one or two bespoke design ideas with the redacted note as
   evidence. 57% match one of the client's two strongest true themes (chance 33%). See `reports/step4/advisor_briefs.csv`.

Run: `python -m spacy download en_core_web_md` (once), `python -m atelier.step4`, then
`notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb`.

## Step 5 results: Advisor Copilot

An AI assistant for client advisors. Ask *"Should I invite C00313 to the private office, and what should I
propose?"* and it uses the models from steps 2–4 as **tools**, drafts a discreet invitation, checks it with
**guardrails**, and **pauses for the advisor's approval**.

```
route ──► gather facts (tools) ──► write ──► guardrails ──► human review (pause) ──► approved / rejected
  └──► refuse (contact details, discounts, unknown client)
```

- **Tools:** CRM lookup · spend forecast with 90% range (step 2) · expected extra euros from a visit and the
  top-20% invite rule (step 3) · taste profile and design ideas from redacted notes (step 4).
- **Agent:** a LangGraph state machine. In **offline mode** (default, no API key) it follows a fixed plan; in
  **Claude mode** the LLM chooses the tools, but it can't switch to another client, and any tool it skips is
  called by the system.
- **Guardrails:** every number in the advisor summary must round-match a tool result; client messages contain no
  figures, personal data, discounts, urgency or exclamation marks; contact-detail and discount requests are refused.
  An LLM draft that breaks a rule is replaced by the safe template.
- **Human-in-the-loop:** nothing is sent. Advisors approve, edit (re-checked) or reject; approvals are logged.
- **Evaluation** (`python -m atelier.copilot.evaluate`): **15/15** golden requests handled correctly, including
  6 refusals and 3 requests that look risky but must *not* be refused, and **9/9** deliberately bad drafts blocked
  for the right reason. The golden set caught a first refusal rule that would have wrongly refused *"What number of
  cars does C00313 own?"* and missed *"Where does C00313 live?"*. Running it on Windows also caught a real bug:
  files were read with Windows' default cp1252 encoding, which garbled "€", so a price slipped past the check. All
  files are now read as UTF-8, and the check catches money however it's written ("EUR 50,000", "$40k", "12 percent").
- **LLM note reader** (`python -m atelier.copilot.llm_notes`, needs an API key): measures whether Claude reads note
  themes better than step 4's zero-shot (48%). Step 4 priced the gap at up to +€0.24M.
- **Ships as:** a Streamlit dashboard (`streamlit run app/advisor_app.py`), a Dockerfile, and a
  [model card](docs/model_card.md) covering intended use, known bias, guardrails and GDPR.

Run: `python -m atelier.copilot.evaluate`, `streamlit run app/advisor_app.py`, or with Docker:
`docker compose up --build`, then open http://localhost:8501 (the first build takes ~5–10 minutes).

## Why simulate?

- Real client data of this kind is private, and should be.
- Only a simulation gives **known true effects** to grade causal models against. With real data you
  never see what a client would have spent without the visit. Here, both outcomes are stored.
- Everything is reproducible from one seed and one YAML file.

**Limitation:** results are only as realistic as the assumptions. Every assumption is a number in
[`config/default.yaml`](config/default.yaml) and is described in the [data dictionary](docs/data_dictionary.md).

## What the world contains

| Table | Rows (default) | |
|---|---|---|
| clients | 5,000 | region, age, wealth tier, collector flag, preferred channel (with realistic missing values) |
| vehicles | ~15,600 | cars owned before and during the window |
| commissions | ~7,300 (~1,600/year) | model, bespoke value, first bespoke?, private-office visit? |
| interactions | ~324,000 | app sessions, event invitations/attendance, service and private-office visits |
| advisor_notes | ~15,000 | free-text CRM notes with typos and fake personal details |
| `hidden.*` | | latent traits, both potential outcomes, true uplift, note themes |

Built-in realism: heavy-tailed wealth (top 10% of clients ≈ 41% of value), a biased event-invitation
policy, confounded private-office visits, and a true effect that **differs by client** (higher for art and
heritage lovers and first-time bespoke buyers, near zero for collectors). That gives uplift models in step 3
something real to find.

## Quickstart

```bash
pip install -e ".[dev,notebook]"
make data       # builds data/inn_on_wheels.duckdb in ~2 s
make test       # 89 tests, incl. "randomised visits recover the true effect"
make notebook   # runs notebooks/01_sanity_checks.ipynb
make step2      # spend models + notebooks/02_spend_models.ipynb
notebooks/03_causal_uplift.ipynb
notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb
make step3      # causal analysis + notebooks/03_causal_uplift.ipynb
notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb
make step4      # client taste from notes + notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb
make step5      # copilot evaluation + notebooks/05_advisor_copilot.ipynb
make app        # Streamlit dashboard
make docker     # docker compose up --build
```

**Windows (no `make`):**
```powershell
python -m atelier.sim.cli          # build the data
python -m pytest -q                # tests (add -m "not slow" to skip the Bayesian fit)
python -m atelier.step2            # step 2 models
python -m atelier.step3            # step 3 causal analysis
python -m spacy download en_core_web_md   # once, for step 4
python -m atelier.step4            # step 4 client taste from notes
python -m atelier.copilot.evaluate # step 5 copilot evaluation
streamlit run app/advisor_app.py   # step 5 dashboard (or: python -m streamlit run app/advisor_app.py)
cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace 02_spend_models.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 03_causal_uplift.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 04_client_taste.ipynb
python -m jupyter nbconvert --to notebook --execute --inplace 05_advisor_copilot.ipynb
```

Options:
- `python -m atelier.sim.cli --n-clients 20000 --seed 7` (overrides)
- `--mlflow` logs config and summary stats to MLflow (`pip install -e ".[mlflow]"`)
- PostgreSQL: set `database.url` to `postgresql://…` (`pip install -e ".[postgres]"`)
- LLM-written notes: `notes.llm_provider: anthropic`, set `ANTHROPIC_API_KEY` in your environment
  (`pip install -e ".[llm]"`). Every note is cached, so it is paid for once. The default offline
  generator needs no key.

## Project layout

```
config/default.yaml          all assumptions
src/atelier/sim/
  config.py                  validated config (pydantic)
  clients.py                 clients, hidden traits, initial fleet
  behaviour.py               monthly behaviour, private-office visits, potential outcomes
  notes.py                   advisor notes (offline phrase banks or LLM + cache)
  world.py                   builds everything; observed vs hidden tables; summary stats
  db.py                      DuckDB / PostgreSQL writer (hidden tables in a separate schema)
  cli.py                     command line
src/atelier/features.py      point-in-time features in SQL (DuckDB), time-based split
src/atelier/models/
  baselines.py               ridge and LightGBM
  bayes.py                   hierarchical Bayesian model (PyMC + nutpie sampler)
  conformal.py               split and Mondrian conformal prediction
src/atelier/step2.py         runs step 2, writes reports/step2/
src/atelier/causal/
  nuisance.py                cross-fitted propensity and outcome models
  ate.py                     naive, regression, IPW, AIPW, double ML
  cate.py                    S-, T-, X- and DR-learners (uplift)
  policy.py                  targeting curves and euro value of invitations
src/atelier/step3.py         runs step 3, writes reports/step3/
src/atelier/nlp/
  pii.py                     redaction: phone pattern + spaCy names + context rule
  embed.py                   spaCy word vectors (or a sentence-transformer, optional)
  classify.py                zero-shot, TF-IDF and embedding theme classifiers
  recommend.py               bespoke design ideas with evidence
config/bespoke_catalogue.yaml  fictional design directions, three per theme
src/atelier/step4.py         runs step 4, writes reports/step4/
src/atelier/copilot/
  hub.py                     trains the step 2-4 models once; answers per client
  agent.py                   LangGraph agent: route, tools, write, guardrails, human review
  guardrails.py              grounding, privacy, tone and scope checks
  writer.py                  advisor summary and client invitation (template or Claude)
  llm_notes.py               LLM note reader, measured against step 4
  evaluate.py                golden test set + bad-draft tests
config/golden_questions.yaml golden advisor requests and deliberately bad drafts
app/advisor_app.py           Streamlit dashboard
Dockerfile                   container for the dashboard
docker-compose.yml           one-command start: docker compose up --build
docs/model_card.md           intended use, performance, limits, guardrails, GDPR
tests/                       simulation tests + step 2 tests (leakage, conformal guarantee, models)
notebooks/01_sanity_checks.ipynb
notebooks/02_spend_models.ipynb
notebooks/03_causal_uplift.ipynb
notebooks/04_client_taste.ipynb
notebooks/05_advisor_copilot.ipynb
docs/data_dictionary.md
```

## Key tests

- **No leakage:** no hidden column (wealth index, true uplift, potential outcomes, note themes) appears in an observed table.
- **Ground truth is recoverable:** with visits assigned by coin flip, the naive comparison matches the planted effect.
- **Confounding is real:** with the default policy, the naive effect is more than twice the true effect.
- **Reproducible:** same seed → identical world; different seed → different world.
