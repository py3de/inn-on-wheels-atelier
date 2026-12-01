"""ModelHub: trains the models from steps 2-4 once and answers questions about one client.

- spend model (step 2): LightGBM + conformal 90% range
- uplift model (step 3): ridge DR-learner + spend-without-visit model, in expected extra euros
- taste (step 4): PII redaction + zero-shot themes + catalogue ideas

Only observed tables are used; the hidden ground truth is never loaded here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from ..causal.cate import DRLearner
from ..causal.nuisance import LGBM_PARAMS, OUTCOME, TREATMENT, design
from ..causal.policy import euro_uplift_score
from ..features import build_features, build_features_for_orders
from ..models.baselines import LGBMModel
from ..models.conformal import SplitConformal

CALIB_START = "2025-07-01"   # last 12 months: conformal calibration + invite threshold
INVITE_SHARE = 0.20          # advisors invite the top 20% by expected extra euros

PRIVATE_OFFICES = {"North America": "New York", "Europe": "Munich", "Middle East": "Dubai",
                   "Asia-Pacific": "Seoul", "China": "Shanghai"}


@dataclass
class ModelHub:
    db: str
    as_of: pd.Timestamp = field(default=None)

    def __post_init__(self):
        df = build_features(self.db)
        self._cats = {c: list(df[c].cat.categories) for c in ["region", "model", "wealth_tier", "preferred_channel"]}
        self.as_of = self.as_of or (df["date"].max() + pd.Timedelta(days=1)).normalize()
        is_recent = (df["date"] >= CALIB_START).to_numpy()

        # Step 2: spend model trained on the past, conformal range calibrated on the last 12 months.
        self.spend = LGBMModel(seed=0).fit(df[~is_recent])
        self.conformal = SplitConformal(0.1).fit(df.loc[is_recent, "log_value"], self.spend.predict_log(df[is_recent]))

        # Step 3: uplift (ridge DR-learner) and spend without a visit, trained on all history.
        x, t, y = design(df), df[TREATMENT].astype(int).to_numpy(), df[OUTCOME].to_numpy()
        self.uplift = DRLearner("ridge").fit(x, t, y, seed=0)
        self.spend0 = lgb.LGBMRegressor(**{**LGBM_PARAMS, "random_state": 0}).fit(x[t == 0], y[t == 0])
        recent = df[is_recent]
        scores = euro_uplift_score(self.spend0.predict(design(recent)), self.uplift.predict(design(recent)))
        self.recent_scores = np.sort(scores)
        self.invite_threshold = float(np.quantile(scores, 1 - INVITE_SHARE))
        self._nlp = None

    # ------------------------------------------------------------------ data access
    def _con(self):
        return duckdb.connect(self.db, read_only=True)

    def client_exists(self, client_id: str) -> bool:
        with self._con() as con:
            return con.execute("SELECT COUNT(*) FROM main.clients WHERE client_id = ?", [client_id]).fetchall()[0][0] > 0

    def lookup_client(self, client_id: str) -> dict:
        with self._con() as con:
            c = con.execute("SELECT * FROM main.clients WHERE client_id = ?", [client_id]).df()
            if c.empty:
                raise KeyError(f"unknown client {client_id}")
            cars = con.execute("SELECT model, purchase_date FROM main.vehicles WHERE client_id = ? "
                               "ORDER BY purchase_date", [client_id]).df()
            orders = con.execute("SELECT date, model, bespoke_value, via_private_office FROM main.commissions "
                                 "WHERE client_id = ? ORDER BY date", [client_id]).df()
        row = c.iloc[0]
        return {
            "client_id": client_id,
            "region": row["region"],
            "private_office": PRIVATE_OFFICES[row["region"]],
            "wealth_tier": row["wealth_tier"],
            "is_collector": bool(row["is_collector"]),
            "tenure_years": float(row["tenure_years"]),
            "preferred_channel": row["preferred_channel"] or "unknown",
            "cars_owned": int(len(cars)),
            "latest_model": cars["model"].iloc[-1] if len(cars) else None,
            "orders_since_2022": int(len(orders)),
            "last_order_date": str(orders["date"].iloc[-1].date()) if len(orders) else None,
            "avg_bespoke_eur": float(orders["bespoke_value"].mean()) if len(orders) else None,
            "visited_private_office_before": bool(orders["via_private_office"].any()) if len(orders) else False,
        }

    # ------------------------------------------------------------------ planned order
    def planned_order(self, client_id: str, model: str | None = None) -> pd.DataFrame:
        """Feature row for the client's NEXT order (default: same model as their latest car)."""
        info = self.lookup_client(client_id)
        model = model or info["latest_model"] or "Meridian"
        with self._con() as con:
            price = con.execute("SELECT MAX(base_price) FROM main.vehicles WHERE model = ?", [model]).fetchall()[0][0]
            order = pd.DataFrame([{
                "commission_id": "PLANNED", "client_id": client_id, "date": self.as_of, "model": model,
                "base_price": price,
                # The CRM doesn't know bespoke orders before 2022: assume "first" if none since then.
                "is_first_bespoke": info["orders_since_2022"] == 0,
                "via_private_office": False,
            }])
            feats = build_features_for_orders(con, order)
        # Keep category levels identical to training.
        for col in ["region", "model", "wealth_tier", "preferred_channel"]:
            feats[col] = pd.Categorical(feats[col].astype(str), categories=self._cats[col])
        return feats

    # ------------------------------------------------------------------ tools' maths
    def forecast_spend(self, client_id: str, model: str | None = None) -> dict:
        f = self.planned_order(client_id, model)
        p_log = self.spend.predict_log(f)
        lo, hi = self.conformal.interval(p_log)
        return {"model": str(f["model"].iloc[0]), "expected_bespoke_eur": float(self.spend.predict_mean(f)[0]),
                "range90_low_eur": float(lo[0]), "range90_high_eur": float(hi[0]),
                "assumed_first_bespoke": bool(f["is_first_bespoke"].iloc[0])}

    def invite_decision(self, client_id: str, model: str | None = None) -> dict:
        f = self.planned_order(client_id, model)
        x = design(f)
        tau = float(self.uplift.predict(x)[0])
        extra = float(euro_uplift_score(self.spend0.predict(x), np.array([tau]))[0])
        pct_rank = float(np.searchsorted(self.recent_scores, extra) / len(self.recent_scores))
        return {"uplift_pct": float(np.expm1(tau) * 100), "expected_extra_eur": extra,
                "invite_threshold_eur": self.invite_threshold,
                "top_pct_of_clients": float(max(0.0, (1 - pct_rank) * 100)),
                "recommend_invite": extra >= self.invite_threshold}

    def taste_and_ideas(self, client_id: str) -> dict:
        from ..nlp.classify import THEMES, ZeroShotClassifier
        from ..nlp.embed import SpacyEmbedder
        from ..nlp.pii import redact
        from ..nlp.recommend import load_catalogue, recommend

        if self._nlp is None:
            emb = SpacyEmbedder()
            cat = load_catalogue(Path(__file__).resolve().parents[3] / "config" / "bespoke_catalogue.yaml")
            self._nlp = {"emb": emb, "zs": ZeroShotClassifier(emb), "cat": cat,
                         "cat_vecs": emb.encode((cat["title"] + ". " + cat["description"]).tolist())}
        with self._con() as con:
            notes = con.execute("SELECT note_id, date, text FROM main.advisor_notes WHERE client_id = ? "
                                "AND date < ? ORDER BY date", [client_id, self.as_of]).df()
        if notes.empty:
            return {"n_notes": 0, "profile": {}, "ideas": []}
        notes["text"] = redact(notes["text"].tolist())        # personal data never leaves this function
        n = self._nlp
        vecs = n["emb"].encode(notes["text"].tolist())
        probs = n["zs"].predict_proba(vectors=vecs)
        prof = probs.mean(axis=0)
        ideas = recommend(notes, vecs, probs, n["cat"], n["cat_vecs"])
        return {"n_notes": int(len(notes)),
                "profile": {t: float(v) for t, v in sorted(zip(THEMES, prof), key=lambda z: -z[1])},
                "ideas": [{k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in i.items()}
                          for i in ideas]}
