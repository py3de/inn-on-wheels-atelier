"""Split conformal prediction on the log scale.

Idea in one line: look at how wrong the model was on data it never trained on (the calibration set),
and widen every future prediction by that much. With n calibration points, a 90% interval covers the
truth at least 90% of the time on average, whatever the model, as long as the future looks like the
calibration period.

Mondrian (group-wise) conformal computes one width per group (e.g. wealth tier), so every group gets
its own guarantee, not only the average client.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The k-th smallest score, k = ceil((n + 1)(1 - alpha)): the finite-sample conformal quantile."""
    n = len(scores)
    if n == 0:
        raise ValueError("no calibration scores")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:  # too few calibration points for this alpha: the interval must be unbounded
        return float("inf")
    return float(np.sort(scores)[k - 1])


class SplitConformal:
    """Symmetric intervals around a point prediction of log(value)."""

    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q_: float | None = None
        self.q_by_group_: dict | None = None

    def fit(self, y_log: np.ndarray, pred_log: np.ndarray, groups: pd.Series | None = None) -> "SplitConformal":
        scores = np.abs(np.asarray(y_log) - np.asarray(pred_log))
        self.q_ = conformal_quantile(scores, self.alpha)
        if groups is not None:
            g = np.asarray(groups)
            self.q_by_group_ = {k: conformal_quantile(scores[g == k], self.alpha) for k in np.unique(g)}
        return self

    def interval(self, pred_log: np.ndarray, groups: pd.Series | None = None) -> tuple[np.ndarray, np.ndarray]:
        pred_log = np.asarray(pred_log)
        if groups is None:
            q = np.full(len(pred_log), self.q_)
        else:
            if self.q_by_group_ is None:
                raise ValueError("fit with groups to use group-wise intervals")
            q = np.array([self.q_by_group_.get(k, self.q_) for k in np.asarray(groups)])
        return np.exp(pred_log - q), np.exp(pred_log + q)


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    y = np.asarray(y)
    return float(np.mean((y >= lo) & (y <= hi)))
