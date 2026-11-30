"""Tests for step 2: features without leakage, time split, conformal guarantees, models."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from atelier.features import build_features, time_split
from atelier.models.baselines import LGBMModel, RidgeModel
from atelier.models.conformal import SplitConformal, conformal_quantile, coverage
from atelier.sim import build_world, load_config
from atelier.sim.db import write_world

CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "w.duckdb"
    write_world(build_world(load_config(CONFIG, n_clients=1500)), f"duckdb:///{path}")
    return str(path)


@pytest.fixture(scope="module")
def feats(db):
    return build_features(db)


def test_one_row_per_commission(db, feats):
    n = duckdb.connect(db, read_only=True).execute("SELECT COUNT(*) FROM commissions").fetchone()[0]
    assert len(feats) == n and feats["commission_id"].is_unique


def test_no_hidden_columns_in_features(feats):
    for col in ["true_uplift", "visit_propensity", "y0_no_visit", "y1_visit", "wealth_index", "engagement"]:
        assert col not in feats.columns


def test_features_only_use_the_past(db, feats):
    """Recompute history features by hand in pandas for a sample and compare."""
    con = duckdb.connect(db, read_only=True)
    inter = con.execute("SELECT * FROM interactions").df()
    comm = con.execute("SELECT * FROM commissions").df()
    inter["date"], comm["date"] = pd.to_datetime(inter["date"]), pd.to_datetime(comm["date"])
    for row in feats.sample(40, random_state=0).itertuples():
        ci = inter[(inter.client_id == row.client_id) & (inter.date < row.date)]
        app = ci[(ci.type == "app_session") & (ci.date >= row.date - pd.Timedelta(days=180))]["count"].sum()
        ev = ci[(ci.type == "event_attended") & (ci.date >= row.date - pd.Timedelta(days=365))]["count"].sum()
        prior = comm[(comm.client_id == row.client_id) & (comm.date < row.date)]
        assert row.app_sessions_6m == app
        assert row.events_attended_12m == ev
        assert row.prior_commissions == len(prior)


def test_time_split_is_ordered_and_disjoint(feats):
    tr, ca, te = time_split(feats)
    assert tr["date"].max() < ca["date"].min() and ca["date"].max() < te["date"].min()
    assert len(tr) + len(ca) + len(te) == len(feats)


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 101, dtype=float)  # n = 100, alpha = 0.1 -> ceil(101 * 0.9) = 91st smallest
    assert conformal_quantile(scores, 0.1) == 91


def test_conformal_coverage_holds_on_synthetic_data():
    rng = np.random.default_rng(0)
    covs = []
    for _ in range(200):
        y_cal, y_test = rng.normal(size=300), rng.normal(size=300)
        cp = SplitConformal(0.1).fit(y_cal, np.zeros(300))
        lo, hi = cp.interval(np.zeros(300))
        covs.append(coverage(np.exp(y_test), lo, hi))
    assert 0.88 <= np.mean(covs) <= 0.93  # guarantee: >= 0.90 on average, and not much more


def test_mondrian_gives_each_group_its_own_width():
    rng = np.random.default_rng(1)
    g = np.repeat(["calm", "wild"], 500)
    y = np.where(g == "calm", rng.normal(0, 0.1, 1000), rng.normal(0, 1.0, 1000))
    cp = SplitConformal(0.1).fit(y, np.zeros(1000), groups=pd.Series(g))
    assert cp.q_by_group_["wild"] > 5 * cp.q_by_group_["calm"]


@pytest.mark.parametrize("model_cls", [RidgeModel, LGBMModel])
def test_baselines_beat_predicting_the_average(feats, model_cls):
    tr, _, te = time_split(feats)
    model = model_cls().fit(tr)
    rmsle = np.sqrt(np.mean((te["log_value"] - model.predict_log(te)) ** 2))
    baseline = np.sqrt(np.mean((te["log_value"] - tr["log_value"].mean()) ** 2))
    assert rmsle < 0.8 * baseline
    assert (model.predict_mean(te) > 0).all()


@pytest.mark.slow
def test_bayes_model_fits_and_converges(feats):
    from atelier.models.bayes import HierarchicalBayesModel

    tr, _, te = time_split(feats)
    model = HierarchicalBayesModel(draws=300, tune=300, chains=2).fit(tr)
    assert model.summary()["r_hat"].max() < 1.05
    lo, hi = model.predictive_interval(te)
    assert 0.8 < coverage(te["bespoke_value"], lo, hi) < 0.99
