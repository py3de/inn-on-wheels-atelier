"""Two non-Bayesian baselines for log(bespoke value).

- RidgeModel: linear model, one-hot categories, no pooling between groups.
- LGBMModel: gradient-boosted trees, the usual strong tabular baseline.
Both predict log(value); intervals come from conformal calibration (see conformal.py).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ..features import BINARY, CATEGORICAL, NUMERIC


class RidgeModel:
    name = "ridge"

    def fit(self, df: pd.DataFrame) -> "RidgeModel":
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
            ("bin", "passthrough", BINARY),
        ])
        self.pipe = make_pipeline(pre, RidgeCV(alphas=np.logspace(-2, 3, 20)))
        self.pipe.fit(self._x(df), df["log_value"])
        # Residual variance -> mean correction when going back from log to euros.
        self.sigma2_ = float(np.var(df["log_value"] - self.pipe.predict(self._x(df))))
        return self

    @staticmethod
    def _x(df):
        x = df[CATEGORICAL + NUMERIC + BINARY].copy()
        x[BINARY] = x[BINARY].astype(float)
        return x

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict(self._x(df))

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df) + self.sigma2_ / 2)


class LGBMModel:
    name = "lightgbm"

    def __init__(self, seed: int = 0):
        self.params = dict(objective="regression", learning_rate=0.03, num_leaves=15, min_child_samples=30,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                           n_estimators=2000, random_state=seed, verbose=-1)

    def fit(self, df: pd.DataFrame) -> "LGBMModel":
        # Early stopping on the LAST 15% of the training period (by time), never on calibration/test data.
        df = df.sort_values("date")
        cut = int(len(df) * 0.85)
        fit_part, val_part = df.iloc[:cut], df.iloc[cut:]
        self.model = lgb.LGBMRegressor(**self.params)
        self.model.fit(self._x(fit_part), fit_part["log_value"],
                       eval_set=[(self._x(val_part), val_part["log_value"])],
                       callbacks=[lgb.early_stopping(100, verbose=False)])
        best = self.model.best_iteration_ or self.params["n_estimators"]
        # Residual variance on held-out data (training residuals would be too optimistic).
        self.sigma2_ = float(np.var(val_part["log_value"] - self.model.predict(self._x(val_part))))
        # Refit on all training data with the chosen number of trees.
        self.model = lgb.LGBMRegressor(**{**self.params, "n_estimators": best}).fit(self._x(df), df["log_value"])
        return self

    @staticmethod
    def _x(df):
        x = df[CATEGORICAL + NUMERIC + BINARY].copy()
        x[BINARY] = x[BINARY].astype(int)
        return x

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._x(df))

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        return np.exp(self.predict_log(df) + self.sigma2_ / 2)
