"""Step 1a: who the clients are (observed attributes + hidden latent traits)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SimConfig

CHANNELS = ["app", "phone", "email", "in_person"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_clients(cfg: SimConfig, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clients, latent).

    clients -> observed table, written to the database.
    latent  -> hidden traits (wealth index, engagement, taste mix); goes into ground_truth only.
    """
    n = cfg.n_clients
    ids = np.array([f"C{i:05d}" for i in range(1, n + 1)])

    region_names = list(cfg.regions)
    region = rng.choice(region_names, size=n, p=[cfg.regions[r].share for r in region_names])

    # Heavy-tailed wealth: a few clients hold most of the spending power.
    log_wealth = rng.normal(0.0, cfg.clients.wealth_sigma, n)
    wealth_index = np.exp(log_wealth)
    q = np.quantile(wealth_index, [0.6, 0.9])
    wealth_tier = np.where(wealth_index >= q[1], "A", np.where(wealth_index >= q[0], "B", "C"))

    age = np.clip(rng.normal(54, 12, n), 25, 90).round()
    tenure_years = np.clip(rng.exponential(6, n), 0, 40).round(1)

    # Collectors are more common among the wealthiest.
    p_collector = np.clip(cfg.clients.collector_rate * (0.5 + 0.5 * wealth_index / wealth_index.mean()), 0, 0.9)
    is_collector = rng.random(n) < p_collector

    engagement = rng.beta(2.0, 3.0, n)  # hidden: how actively the client interacts with the brand

    taste = rng.dirichlet([cfg.taste_concentration] * len(cfg.themes), size=n)

    # Preferred channel depends a little on age; missing more often for low-engagement clients (MAR).
    young = age < 45
    channel = np.where(young, rng.choice(CHANNELS, n, p=[0.5, 0.15, 0.15, 0.2]),
                       rng.choice(CHANNELS, n, p=[0.2, 0.35, 0.15, 0.3]))
    channel = channel.astype(object)
    channel[rng.random(n) < cfg.clients.channel_missing_max * (1 - engagement)] = None

    age_obs = age.astype(float)
    age_obs[rng.random(n) < cfg.clients.age_missing_rate] = np.nan

    clients = pd.DataFrame({
        "client_id": ids,
        "region": region,
        "age": age_obs,
        "wealth_tier": wealth_tier,
        "tenure_years": tenure_years,
        "is_collector": is_collector,
        "preferred_channel": channel,
    })
    latent = pd.DataFrame({"client_id": ids, "wealth_index": wealth_index, "engagement": engagement,
                           "true_age": age})
    for j, theme in enumerate(cfg.themes):
        latent[f"taste_{theme}"] = taste[:, j]
    return clients, latent


def generate_initial_fleet(cfg: SimConfig, clients: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Cars owned before the simulation window starts."""
    model_names = list(cfg.models)
    pop = np.array([cfg.models[m].popularity for m in model_names])
    pop = pop / pop.sum()
    start = pd.Timestamp(cfg.start_date)

    n_cars = 1 + rng.poisson(np.where(clients["is_collector"], 3.0, 0.3))
    owner = np.repeat(clients["client_id"].to_numpy(), n_cars)
    tenure = np.repeat(clients["tenure_years"].to_numpy(), n_cars)
    years_before = rng.uniform(0, np.maximum(tenure, 0.1))
    purchase_date = start - pd.to_timedelta((years_before * 365.25).round(), unit="D")
    model = rng.choice(model_names, size=len(owner), p=pop)
    return pd.DataFrame({
        "client_id": owner,
        "model": model,
        "purchase_date": purchase_date.normalize(),
        "base_price": [cfg.models[m].base_price for m in model],
        "source": "pre_window",
    })
