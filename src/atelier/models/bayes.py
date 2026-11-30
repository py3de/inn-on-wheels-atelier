"""Hierarchical Bayesian model of log(bespoke value), in PyMC.

Why hierarchical? Some region x model combinations have only a handful of commissions (e.g. Zephyr
convertibles in China). A separate estimate per cell would be noisy; one estimate for everyone would
ignore real differences. Partial pooling sits in between: each cell starts from the overall average
and moves away from it only as far as its own data justifies. The less data, the more it borrows.

    log(value) = intercept
               + region effect + model effect + region x model effect      (partially pooled)
               + wealth-tier effect + channel effect                        (partially pooled)
               + numeric and yes/no features x coefficients
               + noise
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pymc as pm

from ..features import BINARY, NUMERIC

GROUPS = ["region", "model", "wealth_tier", "preferred_channel"]
# Parameterisation per group, chosen from sampling diagnostics (see README, step 2).
CENTRED = {"region", "model", "wealth_tier"}


class HierarchicalBayesModel:
    name = "hierarchical_bayes"

    def __init__(self, draws: int = 1000, tune: int = 1000, chains: int = 4, seed: int = 0):
        self.draws, self.tune, self.chains, self.seed = draws, tune, chains, seed

    # ---------- data preparation ----------
    def _design(self, df: pd.DataFrame, fit: bool = False):
        x = df[NUMERIC].astype(float)
        if fit:
            self.medians_ = x.median()
        x = x.fillna(self.medians_)
        if fit:
            self.means_, self.stds_ = x.mean(), x.std().replace(0, 1)
        x = (x - self.means_) / self.stds_
        x = pd.concat([x, df[BINARY].astype(float)], axis=1)
        idx = {g: df[g].cat.codes.to_numpy() for g in GROUPS}
        n_model = len(df["model"].cat.categories)
        idx["region_model"] = idx["region"] * n_model + idx["model"]
        return x.to_numpy(), idx

    # ---------- fitting ----------
    def fit(self, df: pd.DataFrame) -> "HierarchicalBayesModel":
        x, idx = self._design(df, fit=True)
        self.feature_names_ = NUMERIC + BINARY
        sizes = {g: len(df[g].cat.categories) for g in GROUPS}
        sizes["region_model"] = sizes["region"] * sizes["model"]
        self.category_names_ = {g: list(df[g].cat.categories) for g in GROUPS}
        y = df["log_value"].to_numpy()

        with pm.Model() as model:
            intercept = pm.Normal("intercept", mu=y.mean(), sigma=1.0)
            mu = intercept
            for g in ["region", "model", "region_model", "wealth_tier", "preferred_channel"]:
                # Sum-to-zero effects: each group's effects average to zero, so they can't trade off
                # against the intercept.
                scale = pm.HalfNormal(f"sigma_{g}", sigma=0.5 if g != "region_model" else 0.2)
                if g in CENTRED:
                    # Strong effects, lots of data per level -> centred form samples best.
                    effect = pm.ZeroSumNormal(f"effect_{g}", sigma=scale, shape=sizes[g])
                else:
                    # Effects close to zero -> non-centred form avoids the "funnel" sampling problem.
                    z = pm.ZeroSumNormal(f"z_{g}", sigma=1.0, shape=sizes[g])
                    effect = pm.Deterministic(f"effect_{g}", scale * z)
                mu = mu + effect[idx[g]]
            beta = pm.Normal("beta", 0.0, 0.5, shape=x.shape[1])
            mu = mu + pm.math.dot(x, beta)
            sigma = pm.HalfNormal("sigma", 1.0)
            pm.Normal("log_value", mu=mu, sigma=sigma, observed=y)
            self.idata_ = self._sample(model)
        self._cache_posterior()
        return self

    def _sample(self, model):
        try:  # nutpie: fast Rust sampler, no C compiler needed (good on Windows)
            import nutpie  # noqa: F401
            return pm.sample(draws=self.draws, tune=self.tune, chains=self.chains, random_seed=self.seed,
                             nuts_sampler="nutpie", target_accept=0.9, progressbar=False, model=model)
        except ImportError:
            return pm.sample(draws=self.draws, tune=self.tune, chains=self.chains, random_seed=self.seed,
                             target_accept=0.9, progressbar=False, model=model)

    def _cache_posterior(self):
        post = self.idata_.posterior
        if hasattr(post, "to_dataset"):  # ArviZ >= 1.0 returns a DataTree; older versions a Dataset
            post = post.to_dataset()
        post = post.stack(sample=("chain", "draw"))
        self.post_ = {
            "intercept": post["intercept"].to_numpy(),
            "beta": post["beta"].to_numpy().T,                       # (S, p)
            "sigma": post["sigma"].to_numpy(),
            **{f"effect_{g}": post[f"effect_{g}"].to_numpy().T       # (S, levels)
               for g in ["region", "model", "region_model", "wealth_tier", "preferred_channel"]},
        }

    # ---------- prediction ----------
    def _mu_draws(self, df: pd.DataFrame) -> np.ndarray:
        x, idx = self._design(df)
        p = self.post_
        mu = p["intercept"][:, None] + p["beta"] @ x.T                # (S, n)
        for g in ["region", "model", "region_model", "wealth_tier", "preferred_channel"]:
            mu = mu + p[f"effect_{g}"][:, idx[g]]
        return mu

    def predict_log(self, df: pd.DataFrame) -> np.ndarray:
        """Posterior mean of log(value): the point prediction used for conformal calibration."""
        return self._mu_draws(df).mean(axis=0)

    def predict_mean(self, df: pd.DataFrame) -> np.ndarray:
        mu = self._mu_draws(df)
        return np.exp(mu + self.post_["sigma"][:, None] ** 2 / 2).mean(axis=0)

    def predictive_interval(self, df: pd.DataFrame, alpha: float = 0.1, seed: int = 0):
        """Bayesian posterior predictive interval (parameter AND noise uncertainty), in euros."""
        rng = np.random.default_rng(seed)
        mu = self._mu_draws(df)
        draws = mu + rng.normal(size=mu.shape) * self.post_["sigma"][:, None]
        lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
        return np.exp(lo), np.exp(hi)

    # ---------- reporting ----------
    def summary(self) -> pd.DataFrame:
        import arviz as az

        s = az.summary(self.idata_, var_names=["intercept", "beta", "sigma", "sigma_region", "sigma_model",
                                               "sigma_region_model", "sigma_wealth_tier", "sigma_preferred_channel"])
        names = {f"beta[{i}]": f"beta[{n}]" for i, n in enumerate(self.feature_names_)}
        return s.rename(index=names)

    def group_effects(self) -> pd.DataFrame:
        rows = []
        for g in ["region", "model", "wealth_tier", "preferred_channel"]:
            e = self.post_[f"effect_{g}"]
            for j, level in enumerate(self.category_names_[g]):
                rows.append({"group": g, "level": level, "mean": e[:, j].mean(),
                             "low_5": np.quantile(e[:, j], 0.05), "high_95": np.quantile(e[:, j], 0.95)})
        return pd.DataFrame(rows)
