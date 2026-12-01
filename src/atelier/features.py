"""Point-in-time features for every commission (step 2).

Rule: a feature may only use information available BEFORE the commission date. Counting an event
that happened after the order would leak the future into the model and inflate every metric.
Hidden tables are never touched here.
"""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

FEATURE_SQL = """
WITH c AS (
    SELECT k.commission_id, k.client_id, k.date, k.model, k.base_price, k.bespoke_value,
           k.is_first_bespoke, k.via_private_office,
           cl.region, cl.age, cl.wealth_tier, cl.tenure_years, cl.is_collector, cl.preferred_channel
    FROM {orders} k JOIN main.clients cl USING (client_id)
),
inter AS (
    SELECT c.commission_id,
        SUM(CASE WHEN i.type = 'app_session'     AND i.date >= c.date - INTERVAL 180 DAY THEN i.count ELSE 0 END) AS app_sessions_6m,
        SUM(CASE WHEN i.type = 'event_attended'  AND i.date >= c.date - INTERVAL 365 DAY THEN i.count ELSE 0 END) AS events_attended_12m,
        SUM(CASE WHEN i.type = 'event_invite'    AND i.date >= c.date - INTERVAL 365 DAY THEN i.count ELSE 0 END) AS event_invites_12m,
        SUM(CASE WHEN i.type = 'service_visit'   AND i.date >= c.date - INTERVAL 365 DAY THEN i.count ELSE 0 END) AS service_visits_12m
    FROM c LEFT JOIN main.interactions i
      ON i.client_id = c.client_id AND i.date < c.date          -- strictly before the commission
    GROUP BY c.commission_id
),
fleet AS (
    SELECT c.commission_id, COUNT(v.vehicle_id) AS cars_owned_before
    FROM c LEFT JOIN main.vehicles v
      ON v.client_id = c.client_id AND v.purchase_date < c.date
    GROUP BY c.commission_id
),
history AS (
    SELECT c.commission_id,
           COUNT(p.commission_id)   AS prior_commissions,
           AVG(p.bespoke_value)     AS prior_avg_bespoke
    FROM c LEFT JOIN main.commissions p
      ON p.client_id = c.client_id AND p.date < c.date
    GROUP BY c.commission_id
)
SELECT c.*, inter.* EXCLUDE (commission_id), fleet.cars_owned_before,
       history.prior_commissions, history.prior_avg_bespoke
FROM c
JOIN inter   USING (commission_id)
JOIN fleet   USING (commission_id)
JOIN history USING (commission_id)
ORDER BY c.date, c.commission_id
"""

CATEGORICAL = ["region", "model", "wealth_tier", "preferred_channel"]
NUMERIC = ["age", "tenure_years", "app_sessions_6m", "events_attended_12m", "event_invites_12m",
           "service_visits_12m", "cars_owned_before", "prior_commissions", "log_prior_avg_bespoke"]
BINARY = ["is_collector", "is_first_bespoke", "via_private_office", "age_missing", "has_prior_bespoke_value"]
TARGET = "bespoke_value"


def build_features(db_path: str) -> pd.DataFrame:
    con = duckdb.connect(db_path, read_only=True)
    try:
        df = con.execute(FEATURE_SQL.format(orders="main.commissions")).df()
    finally:
        con.close()
    return _finish(df)


def build_features_for_orders(con, orders: pd.DataFrame) -> pd.DataFrame:
    """Same features for orders that are not in the database yet (e.g. a planned next order).

    `orders` needs: commission_id, client_id, date, model, base_price, is_first_bespoke, via_private_office.
    bespoke_value may be missing (it is what we want to predict). Uses exactly the same SQL as training.
    """
    o = orders.copy()
    if "bespoke_value" not in o:
        o["bespoke_value"] = np.nan
    o["date"] = pd.to_datetime(o["date"])
    con.register("_planned_orders", o)
    try:
        df = con.execute(FEATURE_SQL.format(orders="_planned_orders")).df()
    finally:
        con.unregister("_planned_orders")
    return _finish(df)


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    df["age_missing"] = df["age"].isna()
    df["preferred_channel"] = df["preferred_channel"].fillna("unknown")
    df["has_prior_bespoke_value"] = df["prior_avg_bespoke"].notna()
    df["log_prior_avg_bespoke"] = np.log(df["prior_avg_bespoke"])  # NaN when no history: handled per model
    df["log_value"] = np.log(df[TARGET])
    for col in BINARY:
        df[col] = df[col].astype(bool)
    for col in CATEGORICAL:
        df[col] = df[col].astype("category")
    return df


def time_split(df: pd.DataFrame, train_end="2025-01-01", calib_end="2025-07-01"):
    """Train on the past, calibrate on the next half-year, test on the most recent year.

    A random split would let the model learn from the future; a time split mirrors how the model
    would really be used.
    """
    train = df[df["date"] < train_end]
    calib = df[(df["date"] >= train_end) & (df["date"] < calib_end)]
    test = df[df["date"] >= calib_end]
    return train.copy(), calib.copy(), test.copy()
