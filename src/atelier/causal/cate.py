"""Uplift models (CATE): how much would a visit change THIS client's bespoke spend?

S-learner : one model with the visit as a feature; uplift = prediction(visit) - prediction(no visit)
T-learner : two models, one per group; uplift = difference
X-learner : T-learner, then models the imputed individual effects, weighted by the propensity
DR-learner: regress the doubly robust score on the covariates (trees or a ridge regression)

All predict the uplift on the log scale: exp(uplift) - 1 is the % change for that client.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from .nuisance import LGBM_PARAMS, cross_fit, dr_pseudo_outcome


def _lgbm(seed, **kw):
    return lgb.LGBMRegressor(**{**LGBM_PARAMS, "random_state": seed, **kw})


class SLearner:
    name = "S-learner"

    def fit(self, x, t, y, seed=0):
        t, y = np.asarray(t).astype(int), np.asarray(y, dtype=float)
        self.model = _lgbm(seed).fit(x.assign(_visit=t), y)
        return self

    def predict(self, x):
        return self.model.predict(x.assign(_visit=1)) - self.model.predict(x.assign(_visit=0))


class TLearner:
    name = "T-learner"

    def fit(self, x, t, y, seed=0):
        t, y = np.asarray(t).astype(int), np.asarray(y, dtype=float)
        self.m0 = _lgbm(seed).fit(x[t == 0], y[t == 0])
        self.m1 = _lgbm(seed).fit(x[t == 1], y[t == 1])
        return self

    def predict(self, x):
        return self.m1.predict(x) - self.m0.predict(x)


class XLearner:
    name = "X-learner"

    def fit(self, x, t, y, seed=0):
        t, y = np.asarray(t).astype(int), np.asarray(y, dtype=float)
        base = TLearner().fit(x, t, y, seed)
        d1 = y[t == 1] - base.m0.predict(x[t == 1])   # visitors: actual - predicted without visit
        d0 = base.m1.predict(x[t == 0]) - y[t == 0]   # non-visitors: predicted with visit - actual
        self.g1 = _lgbm(seed).fit(x[t == 1], d1)
        self.g0 = _lgbm(seed).fit(x[t == 0], d0)
        self.e = lgb.LGBMClassifier(**{**LGBM_PARAMS, "random_state": seed}).fit(x, t)
        return self

    def predict(self, x):
        e = np.clip(self.e.predict_proba(x)[:, 1], 0.02, 0.98)
        return e * self.g0.predict(x) + (1 - e) * self.g1.predict(x)


class DRLearner:
    """Doubly robust learner. `final="ridge"` gives a simple, readable uplift model."""

    def __init__(self, final: str = "lgbm"):
        self.final = final
        self.name = "DR-learner (ridge)" if final == "ridge" else "DR-learner (trees)"

    def fit(self, x, t, y, seed=0):
        t, y = np.asarray(t).astype(int), np.asarray(y, dtype=float)
        psi = dr_pseudo_outcome(cross_fit(x, t, y, seed=seed), t, y)
        if self.final == "ridge":
            self.columns_ = None
            xd = self._dummies(x, fit=True)
            self.model = RidgeCV(alphas=np.logspace(-1, 4, 30)).fit(xd, psi)
        else:
            # Heavily regularised trees: the uplift signal is small compared with the noise.
            self.model = _lgbm(seed, n_estimators=150, num_leaves=7, min_child_samples=100).fit(x, psi)
        return self

    def _dummies(self, x, fit=False):
        xd = pd.get_dummies(x, dtype=float)
        if fit:
            self.columns_ = xd.columns
            self.medians_ = xd.median()
        xd = xd.reindex(columns=self.columns_, fill_value=0.0).fillna(self.medians_)
        return xd

    def predict(self, x):
        return self.model.predict(self._dummies(x) if self.final == "ridge" else x)

    def coefficients(self) -> pd.Series:
        if self.final != "ridge":
            raise ValueError("coefficients only for the ridge DR-learner")
        return pd.Series(self.model.coef_, index=self.columns_).sort_values()


def all_learners():
    return [SLearner(), TLearner(), XLearner(), DRLearner("lgbm"), DRLearner("ridge")]
