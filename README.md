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
| 3. Causal uplift: does a private-office visit *cause* higher spend? | planned |
| 4. Client taste from advisor notes (NLP) | planned |
| 5. Agentic advisor copilot with human-in-the-loop | planned |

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

Run: `python -m atelier.step2` (~3 min, or `--quick`), then `notebooks/02_spend_models.ipynb`.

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
make test       # 22 tests, incl. "randomised visits recover the true effect"
make notebook   # runs notebooks/01_sanity_checks.ipynb
make step2      # spend models + notebooks/02_spend_models.ipynb
```

**Windows (no `make`):**
```powershell
python -m atelier.sim.cli          # build the data
python -m pytest -q                # tests (add -m "not slow" to skip the Bayesian fit)
python -m atelier.step2            # step 2 models
cd notebooks; python -m jupyter nbconvert --to notebook --execute --inplace 02_spend_models.ipynb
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
tests/                       simulation tests + step 2 tests (leakage, conformal guarantee, models)
notebooks/01_sanity_checks.ipynb
notebooks/02_spend_models.ipynb
docs/data_dictionary.md
```

## Key tests

- **No leakage:** no hidden column (wealth index, true uplift, potential outcomes, note themes) appears in an observed table.
- **Ground truth is recoverable:** with visits assigned by coin flip, the naive comparison matches the planted effect.
- **Confounding is real:** with the default policy, the naive effect is more than twice the true effect.
- **Reproducible:** same seed → identical world; different seed → different world.
