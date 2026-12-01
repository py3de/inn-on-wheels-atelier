"""Average effect of a private-office visit on log(bespoke value), five ways.

All estimates are on the log scale; exp(estimate) - 1 is the % change in bespoke spend.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .nuisance import Nuisance, dr_pseudo_outcome

Z95 = 1.959964


def _arr(*a):
    return [np.asarray(v, dtype=float) for v in a]


def naive(t: np.ndarray, y: np.ndarray) -> dict:
    """Visitors vs non-visitors. Mixes the visit effect with WHO visits."""
    t, y = _arr(t, y)
    a, b = y[t == 1], y[t == 0]
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return _result(a.mean() - b.mean(), se)


def regression(x: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> dict:
    """Linear regression of log value on the visit + covariates (one-hot, median-imputed)."""
    t, y = _arr(t, y)
    xd = pd.get_dummies(x, drop_first=True, dtype=float)
    xd = xd.fillna(xd.median())
    xd.insert(0, "T", t.astype(float))
    fit = LinearRegression().fit(xd, y)
    resid = y - fit.predict(xd)
    xm = np.column_stack([np.ones(len(xd)), xd.to_numpy()])
    # HC1 robust standard error for the visit coefficient
    bread = np.linalg.pinv(xm.T @ xm)
    meat = xm.T @ (xm * resid[:, None] ** 2)
    cov = bread @ meat @ bread * len(y) / (len(y) - xm.shape[1])
    return _result(fit.coef_[0], np.sqrt(cov[1, 1]))


def ipw(nu: Nuisance, t: np.ndarray, y: np.ndarray) -> dict:
    """Inverse propensity weighting (normalised): re-weight so visitors and non-visitors look alike."""
    t, y = _arr(t, y)
    w1, w0 = t / nu.e, (1 - t) / (1 - nu.e)
    est = np.sum(w1 * y) / np.sum(w1) - np.sum(w0 * y) / np.sum(w0)
    return _result(est, np.nan)  # no closed-form SE reported; see AIPW for inference


def aipw(nu: Nuisance, t: np.ndarray, y: np.ndarray) -> dict:
    """Augmented IPW (doubly robust), with an influence-function standard error."""
    t, y = _arr(t, y)
    psi = dr_pseudo_outcome(nu, t, y)
    return _result(psi.mean(), psi.std(ddof=1) / np.sqrt(len(psi)))


def dml_plr(nu: Nuisance, t: np.ndarray, y: np.ndarray) -> dict:
    """Double ML, partially linear model (Robinson): regress outcome residuals on treatment residuals.
    Assumes one constant effect; robust to how covariates enter."""
    t, y = _arr(t, y)
    ry, rt = y - nu.m, t - nu.e
    theta = np.sum(rt * ry) / np.sum(rt * rt)
    eps = ry - theta * rt
    se = np.sqrt(np.mean(rt ** 2 * eps ** 2) / len(y)) / np.mean(rt ** 2)
    return _result(theta, se)


def _result(est: float, se: float) -> dict:
    est, se = float(est), float(se)
    lo, hi = (est - Z95 * se, est + Z95 * se) if np.isfinite(se) else (np.nan, np.nan)
    return {"log_effect": est, "se": se, "ci_low": lo, "ci_high": hi,
            "pct_effect": float(np.expm1(est)), "pct_ci_low": float(np.expm1(lo)), "pct_ci_high": float(np.expm1(hi))}


def median_over_seeds(results: list[dict]) -> dict:
    """DML practice: repeat cross-fitting with different splits and take the median (estimate and SE)."""
    est = float(np.median([r["log_effect"] for r in results]))
    se = float(np.median([r["se"] for r in results]))
    out = _result(est, se)
    out["n_seeds"] = len(results)
    return out
