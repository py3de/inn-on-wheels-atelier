"""Build the whole Inn on Wheels client world from a config."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .behaviour import simulate_behaviour
from .clients import generate_clients, generate_initial_fleet
from .config import SimConfig
from .notes import generate_notes

# Tables a model may use. Everything else is hidden ground truth.
OBSERVED_TABLES = ["clients", "vehicles", "commissions", "interactions", "advisor_notes"]
HIDDEN_TABLES = ["ground_truth_clients", "ground_truth_commissions", "ground_truth_notes"]


@dataclass
class World:
    tables: dict[str, pd.DataFrame]

    @property
    def observed(self) -> dict[str, pd.DataFrame]:
        return {k: self.tables[k] for k in OBSERVED_TABLES}

    @property
    def hidden(self) -> dict[str, pd.DataFrame]:
        return {k: self.tables[k] for k in HIDDEN_TABLES}


def build_world(cfg: SimConfig) -> World:
    # Separate random streams per component: changing the notes never changes the commissions.
    seeds = np.random.SeedSequence(cfg.seed).spawn(4)
    rng_clients, rng_fleet, rng_behaviour, rng_notes = (np.random.default_rng(s) for s in seeds)

    clients, latent = generate_clients(cfg, rng_clients)
    fleet = generate_initial_fleet(cfg, clients, rng_fleet)
    sim = simulate_behaviour(cfg, clients, latent, fleet, rng_behaviour)
    notes = generate_notes(cfg, clients, latent, rng_notes)

    taste_cols = [c for c in latent.columns if c.startswith("taste_")]
    gt_clients = latent.copy()
    gt_clients["dominant_theme"] = latent[taste_cols].idxmax(axis=1).str.removeprefix("taste_")

    tables = {
        "clients": clients,
        "vehicles": sim["vehicles"],
        "commissions": sim["commissions"],
        "interactions": sim["interactions"],
        "advisor_notes": notes.drop(columns=[c for c in notes.columns if c.startswith("_")]),
        "ground_truth_clients": gt_clients,
        "ground_truth_commissions": sim["ground_truth_commissions"],
        "ground_truth_notes": notes[["note_id", "_theme", "_phrase_id", "_pii_type", "_pii_value"]].rename(
            columns=lambda c: c.lstrip("_")),
    }
    return World(tables)


def summary_stats(world: World) -> dict[str, float]:
    """Headline numbers, used by the CLI, MLflow and the tests."""
    c = world.tables["commissions"]
    gt = world.tables["ground_truth_commissions"]
    years = (c["date"].max() - c["date"].min()).days / 365.25
    v = c["via_private_office"]
    naive = c.loc[v, "bespoke_value"].mean() / c.loc[~v, "bespoke_value"].mean() - 1
    true_avg = gt["y1_visit"].sum() / gt["y0_no_visit"].sum() - 1
    att = (gt.loc[v.values, "y1_visit"].sum() / gt.loc[v.values, "y0_no_visit"].sum()) - 1
    vals = np.sort(c["bespoke_value"].to_numpy())[::-1]
    return {
        "n_clients": float(len(world.tables["clients"])),
        "n_commissions": float(len(c)),
        "commissions_per_year": len(c) / years,
        "visit_rate": float(v.mean()),
        "mean_bespoke_value": float(c["bespoke_value"].mean()),
        "top10pct_value_share": float(vals[: max(1, len(vals) // 10)].sum() / vals.sum()),
        "naive_visit_effect": float(naive),
        "true_avg_visit_effect": float(true_avg),
        "true_effect_on_visitors": float(att),
        "n_notes": float(len(world.tables["advisor_notes"])),
    }
