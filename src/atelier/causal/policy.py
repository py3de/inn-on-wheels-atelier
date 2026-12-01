"""Turn uplift estimates into a decision: whom should advisors invite to a private office?

Value of inviting client i (in euros) = spend without a visit x uplift.
Because the effect is multiplicative, a small uplift on a big spender can be worth more than a big
uplift on a small spender, so we rank by EXPECTED EXTRA EUROS, not by % uplift alone.
"""
from __future__ import annotations

import numpy as np


def euro_uplift_score(log_spend_no_visit: np.ndarray, log_uplift: np.ndarray) -> np.ndarray:
    return np.exp(log_spend_no_visit) * np.expm1(log_uplift)


def targeting_curve(score: np.ndarray, true_gain_eur: np.ndarray, shares=np.linspace(0, 1, 51)) -> np.ndarray:
    """Cumulative TRUE extra euros when inviting the top x% by `score` (needs the hidden truth)."""
    order = np.argsort(-score)
    cum = np.concatenate([[0.0], np.cumsum(true_gain_eur[order])])
    k = np.round(shares * len(score)).astype(int)
    return cum[k]


def gain_at(score: np.ndarray, true_gain_eur: np.ndarray, share: float) -> float:
    k = int(round(share * len(score)))
    return float(true_gain_eur[np.argsort(-score)[:k]].sum())


def random_gain(true_gain_eur: np.ndarray, share: float) -> float:
    """Expected value of inviting a random share of clients."""
    return float(true_gain_eur.mean() * round(share * len(true_gain_eur)))


def estimated_uplift_curve(score: np.ndarray, dr_scores: np.ndarray, shares=np.linspace(0, 1, 51)) -> np.ndarray:
    """What you can do WITHOUT the truth: average doubly robust score among the top x% by `score`.
    If the model ranks well, clients it puts first should show a higher estimated uplift."""
    order = np.argsort(-score)
    out = []
    for s in shares:
        k = max(1, int(round(s * len(score))))
        out.append(dr_scores[order[:k]].mean())
    return np.array(out)
