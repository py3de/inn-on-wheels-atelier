"""Cross-fitted "nuisance" models: the helper predictions every causal estimator needs.

    e(x)  = P(visit | x)                 propensity: how likely this client was to visit
    m0(x) = E[log value | x, no visit]   expected spend without a visit
    m1(x) = E[log value | x, visit]      expected spend with a visit
    m(x)  = E[log value | x]             expected spend, ignoring the visit (for DML)

Cross-fitting: split the data into K folds; predict each fold with models trained on the OTHER folds.
Then no observation is predicted by a model that saw it, which removes overfitting bias from the
causal estimates (the key trick of double/debiased machine learning).
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from ..features import BINARY, CATEGORICAL, NUMERIC

TREATMENT = "via_private_office"
OUTCOME = "log_value"
COVARIATES = CATEGORICAL + NUMERIC + [b for b in BINARY if b != TREATMENT]

LGBM_PARAMS = dict(learning_rate=0.03, num_leaves=15, min_child_samples=50, n_estimators=300,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def design(df: pd.DataFrame, extra: tuple[str, ...] = ()) -> pd.DataFrame:
    """Covariates measured BEFORE the visit decision. `extra` is only for oracle experiments."""
    x = df[COVARIATES + list(extra)].copy()
    for b in BINARY:
        if b in x:
            x[b] = x[b].astype(int)
    return x


@dataclass
class Nuisance:
    e: np.ndarray
    m0: np.ndarray
    m1: np.ndarray
    m: np.ndarray


def cross_fit(x: pd.DataFrame, t: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0,
              clip: float = 0.02) -> Nuisance:
    t, y = np.asarray(t).astype(int), np.asarray(y, dtype=float)
    n = len(x)
    e, m0, m1, m = (np.zeros(n) for _ in range(4))
    params = {**LGBM_PARAMS, "random_state": seed}
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, t):
        xt, xs = x.iloc[train], x.iloc[test]
        e[test] = lgb.LGBMClassifier(**params).fit(xt, t[train]).predict_proba(xs)[:, 1]
        m[test] = lgb.LGBMRegressor(**params).fit(xt, y[train]).predict(xs)
        for arm, out in ((0, m0), (1, m1)):
            idx = train[t[train] == arm]
            out[test] = lgb.LGBMRegressor(**params).fit(x.iloc[idx], y[idx]).predict(xs)
    # Clip extreme propensities: a client with e = 0.001 would get a weight of 1,000 and dominate.
    return Nuisance(np.clip(e, clip, 1 - clip), m0, m1, m)


def dr_pseudo_outcome(nu: Nuisance, t: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Doubly robust score per observation. Its average is the AIPW effect; regressing it on x gives
    the DR-learner. Correct if EITHER the propensity OR the outcome models are right."""
    return (nu.m1 - nu.m0 + t * (y - nu.m1) / nu.e - (1 - t) * (y - nu.m0) / (1 - nu.e))
