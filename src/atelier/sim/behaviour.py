"""Step 1b: what clients do over time, and the planted causal ground truth.

Month by month, every client may: use the app, get invited to (and attend) an event, visit a
private office, have a car serviced, and commission a new car. For each commission we compute BOTH
potential outcomes (bespoke value with and without a private-office visit) and only reveal the one
that happened. The other one, and the true effect, go to the hidden ground-truth table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .clients import sigmoid
from .config import SimConfig


def _random_day(month_start: pd.Timestamp, n: int, rng: np.random.Generator, end: pd.Timestamp) -> pd.DatetimeIndex:
    days_in_month = month_start.days_in_month
    dates = month_start + pd.to_timedelta(rng.integers(0, days_in_month, n), unit="D")
    return pd.DatetimeIndex(np.minimum(dates.values, end.to_datetime64()))


def visit_propensity(cfg: SimConfig, log_wealth, engagement, po_access) -> np.ndarray:
    t = cfg.treatment
    if t.randomise:
        return np.full(len(log_wealth), 0.5)
    return sigmoid(t.intercept + t.wealth_coef * log_wealth + t.engagement_coef * engagement
                   + t.access_coef * po_access)


def true_uplift(cfg: SimConfig, art_heritage, is_first, is_collector) -> np.ndarray:
    u = cfg.uplift
    tau = (u.base + u.art_heritage_coef * art_heritage + u.first_time_bonus * is_first
           - u.collector_penalty * is_collector)
    return np.clip(tau, 0.0, None)


def simulate_behaviour(cfg: SimConfig, clients: pd.DataFrame, latent: pd.DataFrame,
                       fleet: pd.DataFrame, rng: np.random.Generator) -> dict[str, pd.DataFrame]:
    start, end = pd.Timestamp(cfg.start_date), pd.Timestamp(cfg.end_date)
    months = pd.date_range(start, end, freq="MS")
    n = len(clients)
    cid = clients["client_id"].to_numpy()

    b = cfg.behaviour
    log_wealth = np.log(latent["wealth_index"].to_numpy())
    engagement = latent["engagement"].to_numpy()
    is_collector = clients["is_collector"].to_numpy().astype(bool)
    region = clients["region"].to_numpy()
    po_access = np.array([cfg.regions[r].po_access for r in region])
    spend_mult = np.array([cfg.regions[r].spend_mult for r in region])
    art_heritage = (latent["taste_art"] + latent["taste_heritage"]).to_numpy()
    legacy_taste = latent.get("taste_family_legacy", pd.Series(0.0, index=latent.index)).to_numpy()

    model_names = list(cfg.models)
    pop = np.array([cfg.models[m].popularity for m in model_names])
    price = np.array([cfg.models[m].base_price for m in model_names])
    price_z = (price - price.mean()) / price.std()

    cars_owned = fleet.groupby("client_id").size().reindex(cid).fillna(0).to_numpy().astype(float).copy()
    # Before the window, clients who already own a car have commissioned bespoke with ~60% probability.
    has_prior_bespoke = (cars_owned > 0) & (rng.random(n) < 0.6)
    last_event_month = np.full(n, -99)

    interactions, commissions, new_cars, gt_rows = [], [], [], []
    commission_counter = 0

    for m_idx, month in enumerate(months):
        # --- App usage (monthly counts) ---
        sessions = rng.poisson(engagement * b.app_sessions_per_month)
        active = sessions > 0
        interactions.append(pd.DataFrame({"client_id": cid[active], "date": month, "type": "app_session",
                                          "count": sessions[active]}))

        # --- Events: invitations every quarter, by a policy that favours rich, engaged clients ---
        if month.month in (3, 6, 9, 12):
            p_inv = sigmoid(-1.5 + 1.0 * log_wealth + 2.0 * engagement)
            invited = rng.random(n) < p_inv
            attended = invited & (rng.random(n) < 0.25 + 0.5 * engagement)
            d = _random_day(month, invited.sum(), rng, end)
            interactions.append(pd.DataFrame({"client_id": cid[invited], "date": d, "type": "event_invite", "count": 1}))
            interactions.append(pd.DataFrame({"client_id": cid[attended], "date": d[attended[invited]],
                                              "type": "event_attended", "count": 1}))
            last_event_month[attended] = m_idx

        # --- Service visits ---
        n_service = rng.poisson(cars_owned * b.service_rate_per_year / 12)
        has_service = n_service > 0
        interactions.append(pd.DataFrame({"client_id": cid[has_service], "date": _random_day(month, has_service.sum(), rng, end),
                                          "type": "service_visit", "count": n_service[has_service]}))

        # --- Private-office visits without a purchase (browsing) ---
        browse = rng.random(n) < b.browse_visit_rate_per_year / 12 * po_access * (0.5 + engagement)
        interactions.append(pd.DataFrame({"client_id": cid[browse], "date": _random_day(month, browse.sum(), rng, end),
                                          "type": "private_office_visit", "count": 1}))

        # --- New car commissions ---
        hazard = b.monthly_purchase_rate * np.where(is_collector, b.collector_purchase_mult, 1.0)
        hazard = hazard * np.where(m_idx - last_event_month <= 6, b.event_boost, 1.0)
        buys = rng.random(n) < hazard
        k = int(buys.sum())
        if k == 0:
            continue
        idx = np.flatnonzero(buys)

        # Model choice: wealthier clients lean towards pricier models.
        logits = np.log(pop)[None, :] + 0.5 * log_wealth[idx, None] * price_z[None, :]
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        choice = np.array([rng.choice(len(model_names), p=p) for p in probs])
        model = np.array(model_names)[choice]
        base_price = price[choice]
        share = np.array([cfg.models[m].bespoke_share for m in model])

        is_first = ~has_prior_bespoke[idx]
        e = visit_propensity(cfg, log_wealth[idx], engagement[idx], po_access[idx])
        visited = rng.random(k) < e
        tau = true_uplift(cfg, art_heritage[idx], is_first, is_collector[idx])

        o = cfg.outcome
        noise = rng.normal(-o.noise_sigma ** 2 / 2, o.noise_sigma, k)  # mean-one log-normal noise
        y0 = (base_price * share * spend_mult[idx] * np.exp(o.wealth_elasticity * log_wealth[idx])
              * np.exp(o.theme_effect * (art_heritage[idx] + legacy_taste[idx])) * np.exp(noise))
        y1 = y0 * (1 + tau)
        observed = np.where(visited, y1, y0)

        dates = _random_day(month, k, rng, end)
        ids = [f"K{commission_counter + i + 1:06d}" for i in range(k)]
        commission_counter += k

        commissions.append(pd.DataFrame({
            "commission_id": ids, "client_id": cid[idx], "model": model, "date": dates,
            "base_price": base_price, "bespoke_value": observed.round(-2),
            "is_first_bespoke": is_first, "via_private_office": visited,
        }))
        new_cars.append(pd.DataFrame({"client_id": cid[idx], "model": model, "purchase_date": dates.normalize(),
                                      "base_price": base_price, "source": "commission"}))
        gt_rows.append(pd.DataFrame({
            "commission_id": ids, "client_id": cid[idx], "visit_propensity": e, "true_uplift": tau,
            "y0_no_visit": y0.round(-2), "y1_visit": y1.round(-2),
        }))
        # Visit happens 3-60 days before the commission (not before the window starts).
        visit_dates = dates[visited] - pd.to_timedelta(rng.integers(3, 61, visited.sum()), unit="D")
        visit_dates = pd.DatetimeIndex(np.maximum(visit_dates.values, start.to_datetime64()))
        interactions.append(pd.DataFrame({"client_id": cid[idx][visited], "date": visit_dates,
                                          "type": "private_office_visit", "count": 1}))

        has_prior_bespoke[idx] = True
        cars_owned[idx] += 1

    inter = pd.concat(interactions, ignore_index=True)
    inter["date"] = pd.to_datetime(inter["date"]).dt.normalize()
    inter = inter.sort_values(["date", "client_id", "type"]).reset_index(drop=True)

    comm = pd.concat(commissions, ignore_index=True)
    vehicles = pd.concat([fleet, *new_cars], ignore_index=True)
    vehicles.insert(0, "vehicle_id", [f"V{i:06d}" for i in range(1, len(vehicles) + 1)])
    gt_comm = pd.concat(gt_rows, ignore_index=True)
    return {"interactions": inter, "commissions": comm, "vehicles": vehicles, "ground_truth_commissions": gt_comm}
