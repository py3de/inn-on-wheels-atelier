"""Tests for step 3. The estimators are checked on small synthetic datasets with a KNOWN effect,
independent of the Inn on Wheels simulator, so a bug in one cannot hide a bug in the other."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atelier.causal import ate
from atelier.causal.cate import DRLearner, SLearner, TLearner, XLearner
from atelier.causal.nuisance import COVARIATES, TREATMENT, cross_fit
from atelier.causal.policy import euro_uplift_score, gain_at, random_gain, targeting_curve


def confounded_data(n=4000, effect=0.2, hetero=0.0, seed=0):
    """x1 drives both the visit and the outcome (confounder). True effect = effect + hetero * x2."""
    rng = np.random.default_rng(seed)
    x = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
    p = 1 / (1 + np.exp(-(-0.5 + 1.2 * x["x1"])))
    t = (rng.random(n) < p).astype(int)
    tau = effect + hetero * x["x2"].to_numpy()
    y = 1.0 + 0.8 * x["x1"].to_numpy() + 0.3 * x["x3"].to_numpy() + tau * t + rng.normal(0, 0.5, n)
    return x, t, y, tau


def test_covariates_exclude_treatment_and_hidden_columns():
    assert TREATMENT not in COVARIATES
    for hidden in ["true_uplift", "visit_propensity", "y0_no_visit", "y1_visit", "wealth_index", "engagement"]:
        assert hidden not in COVARIATES


def test_naive_is_biased_but_adjusted_estimators_recover_the_effect():
    x, t, y, _ = confounded_data()
    assert ate.naive(t, y)["log_effect"] > 0.5  # confounding pushes it far above 0.2
    nu = cross_fit(x, t, y, seed=0)
    for res in [ate.aipw(nu, t, y), ate.dml_plr(nu, t, y), ate.regression(x, t, y)]:
        assert abs(res["log_effect"] - 0.2) < 0.06
        assert res["ci_low"] < 0.2 < res["ci_high"]
    assert abs(ate.ipw(nu, t, y)["log_effect"] - 0.2) < 0.1


def test_aipw_confidence_interval_has_roughly_nominal_coverage():
    covered = []
    for s in range(12):
        x, t, y, _ = confounded_data(n=2000, seed=100 + s)
        r = ate.aipw(cross_fit(x, t, y, seed=s), t, y)
        covered.append(r["ci_low"] < 0.2 < r["ci_high"])
    assert np.mean(covered) >= 0.75  # 95% nominal; small number of repetitions


def test_propensity_is_clipped():
    x, t, y, _ = confounded_data(n=1500)
    nu = cross_fit(x, t, y, clip=0.05)
    assert nu.e.min() >= 0.05 and nu.e.max() <= 0.95


@pytest.mark.parametrize("learner", [SLearner(), TLearner(), XLearner(), DRLearner("lgbm"), DRLearner("ridge")])
def test_uplift_learners_find_heterogeneity(learner):
    x, t, y, tau = confounded_data(n=5000, effect=0.2, hetero=0.25)
    pred = learner.fit(x, t, y, seed=0).predict(x)
    assert np.corrcoef(pred, tau)[0, 1] > 0.5
    assert abs(pred.mean() - 0.2) < 0.08


def test_dr_ridge_coefficients_point_the_right_way():
    x, t, y, _ = confounded_data(n=5000, effect=0.2, hetero=0.25)
    coefs = DRLearner("ridge").fit(x, t, y).coefficients()
    assert coefs["x2"] > 0.15 and abs(coefs["x3"]) < 0.08


def test_targeting_curve_and_gains():
    rng = np.random.default_rng(0)
    gain = rng.gamma(2.0, 1000.0, 1000)
    curve = targeting_curve(gain, gain)
    assert curve[0] == 0 and np.isclose(curve[-1], gain.sum())
    assert np.all(np.diff(curve) >= 0)
    oracle = gain_at(gain, gain, 0.2)
    assert oracle >= gain_at(rng.random(1000), gain, 0.2)
    assert oracle > random_gain(gain, 0.2)
    assert np.isclose(random_gain(gain, 1.0), gain.sum())


def test_euro_score_prefers_big_spenders_at_equal_uplift():
    s = euro_uplift_score(np.log(np.array([100_000.0, 10_000.0])), np.log1p(np.array([0.1, 0.1])))
    assert s[0] > s[1] and np.isclose(s[0], 10_000)


@pytest.mark.slow
def test_step3_runs_end_to_end(tmp_path):
    from atelier.sim import build_world, load_config
    from atelier.sim.db import write_world
    from atelier.step3 import main

    cfg = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    db = tmp_path / "w.duckdb"
    write_world(build_world(load_config(cfg, n_clients=2000)), f"duckdb:///{db}")
    main(["--db", str(db), "--out", str(tmp_path / "out"), "--seeds", "1"])
    for f in ["metrics.json", "targeting_curves.csv", "invite_list_top20.csv", "balance.csv"]:
        assert (tmp_path / "out" / f).exists()
