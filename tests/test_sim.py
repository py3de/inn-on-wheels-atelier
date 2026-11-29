"""Tests for the Inn on Wheels simulator.

Small worlds keep the suite fast; the causal tests use a bigger one so the averages are stable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from atelier.sim import build_world, load_config, summary_stats
from atelier.sim.db import read_table, write_world
from atelier.sim.world import HIDDEN_TABLES, OBSERVED_TABLES

CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"


def small_cfg(**kw):
    cfg = load_config(CONFIG, n_clients=kw.pop("n_clients", 800), **kw)
    return cfg


@pytest.fixture(scope="module")
def world():
    return build_world(small_cfg())


def test_all_tables_present(world):
    assert set(world.tables) == set(OBSERVED_TABLES + HIDDEN_TABLES)
    for name, df in world.tables.items():
        assert len(df) > 0, name


def test_hidden_information_does_not_leak(world):
    leaky = {"wealth_index", "engagement", "true_uplift", "visit_propensity", "y0_no_visit", "y1_visit",
             "theme", "_theme", "true_age"}
    for name, df in world.observed.items():
        assert not leaky & set(df.columns), f"{name} leaks {leaky & set(df.columns)}"
        assert not any(c.startswith("taste_") for c in df.columns), name


def test_keys_are_unique_and_consistent(world):
    t = world.tables
    assert t["clients"]["client_id"].is_unique
    assert t["commissions"]["commission_id"].is_unique
    assert t["vehicles"]["vehicle_id"].is_unique
    assert t["advisor_notes"]["note_id"].is_unique
    known = set(t["clients"]["client_id"])
    for name in ["vehicles", "commissions", "interactions", "advisor_notes"]:
        assert set(t[name]["client_id"]) <= known, name
    assert set(t["ground_truth_commissions"]["commission_id"]) == set(t["commissions"]["commission_id"])


def test_dates_inside_window(world):
    cfg = small_cfg()
    start, end = pd.Timestamp(cfg.start_date), pd.Timestamp(cfg.end_date)
    for name in ["commissions", "interactions", "advisor_notes"]:
        d = pd.to_datetime(world.tables[name]["date"])
        assert d.min() >= start and d.max() <= end, name
    pre = world.tables["vehicles"].query("source == 'pre_window'")["purchase_date"]
    assert (pre <= start).all()


def test_values_are_plausible(world):
    c = world.tables["commissions"]
    assert (c["bespoke_value"] > 0).all()
    assert (c["bespoke_value"] < c["base_price"] * 5).all()
    gt = world.tables["ground_truth_commissions"]
    assert gt["visit_propensity"].between(0, 1).all()
    assert (gt["true_uplift"] >= 0).all()
    # observed value is exactly one of the two potential outcomes
    m = c.merge(gt, on="commission_id")
    expected = np.where(m["via_private_office"], m["y1_visit"], m["y0_no_visit"])
    assert np.allclose(m["bespoke_value"], expected)


def test_same_seed_same_world():
    a, b = build_world(small_cfg(n_clients=300)), build_world(small_cfg(n_clients=300))
    for name in a.tables:
        pd.testing.assert_frame_equal(a.tables[name], b.tables[name])


def test_different_seed_different_world():
    a, b = build_world(small_cfg(n_clients=300, seed=1)), build_world(small_cfg(n_clients=300, seed=2))
    assert not a.tables["commissions"]["bespoke_value"].equals(b.tables["commissions"]["bespoke_value"])


def test_volume_is_realistic():
    s = summary_stats(build_world(load_config(CONFIG)))
    assert 1000 <= s["commissions_per_year"] <= 2000
    assert 0.15 <= s["visit_rate"] <= 0.45
    assert s["top10pct_value_share"] > 0.25  # a few clients carry a lot of value


def test_naive_comparison_overstates_the_effect():
    """With the default (confounded) policy, the naive visit effect is clearly too high."""
    s = summary_stats(build_world(load_config(CONFIG)))
    assert s["naive_visit_effect"] > 2 * s["true_avg_visit_effect"]


def test_randomised_visits_recover_the_true_effect():
    """If visits were assigned by coin flip, the naive comparison should match the planted truth."""
    cfg = load_config(CONFIG, n_clients=15000)
    cfg.treatment.randomise = True
    s = summary_stats(build_world(cfg))
    assert abs(s["naive_visit_effect"] - s["true_avg_visit_effect"]) < 0.04


def test_notes_follow_hidden_taste(world):
    """The theme a note talks about is drawn from the client's taste mix."""
    t = world.tables
    notes = t["ground_truth_notes"].merge(t["advisor_notes"][["note_id", "client_id"]], on="note_id")
    gt = t["ground_truth_clients"].set_index("client_id")
    hit = [gt.at[c, "dominant_theme"] == th for c, th in zip(notes["client_id"], notes["theme"])]
    assert np.mean(hit) > 0.5  # chance would be ~1/6


def test_duckdb_roundtrip(tmp_path, world):
    path = tmp_path / "w.duckdb"
    write_world(world, f"duckdb:///{path}")
    clients = read_table(str(path), "clients")
    hidden = read_table(str(path), "ground_truth_commissions", schema="hidden")
    assert len(clients) == len(world.tables["clients"])
    assert len(hidden) == len(world.tables["ground_truth_commissions"])
