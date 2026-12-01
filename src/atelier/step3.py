"""Step 3: does a private-office visit CAUSE higher bespoke spend, and for whom?

    python -m atelier.step3            # ~2-4 min
    python -m atelier.step3 --seeds 2  # faster

Part A - average effect: naive, regression, IPW, AIPW, double ML, each graded against the truth.
Part B - uplift models: which clients benefit most (trained on the past, tested on the latest year).
Part C - decision: whom to invite, valued in extra euros.

The hidden ground truth is loaded ONLY to grade results, never as a model input (except in the
explicitly labelled "oracle" experiment that shows what the missing data is worth).
Results go to reports/step3/; notebooks/03_causal_uplift.ipynb turns them into charts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .causal import ate
from .causal.cate import DRLearner, all_learners
from .causal.nuisance import LGBM_PARAMS, OUTCOME, TREATMENT, cross_fit, design, dr_pseudo_outcome
from .causal.policy import estimated_uplift_curve, euro_uplift_score, gain_at, random_gain, targeting_curve
from .features import build_features

TARGET_SHARE = 0.20       # advisors can invite 20% of upcoming clients
TEST_START = "2025-07-01"
SHARES = np.linspace(0, 1, 51)


def load(db: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = build_features(db)
    con = duckdb.connect(db, read_only=True)
    try:
        truth = con.execute("""
            SELECT g.commission_id, g.true_uplift, g.y0_no_visit, g.visit_propensity,
                   c.wealth_index, c.engagement, c.taste_art + c.taste_heritage AS taste_art_heritage
            FROM hidden.ground_truth_commissions g JOIN hidden.ground_truth_clients c USING (client_id)
        """).df()
    finally:
        con.close()
    truth = df[["commission_id"]].merge(truth, on="commission_id", how="left")
    return df, truth


def balance_table(x: pd.DataFrame, t: np.ndarray, e: np.ndarray) -> pd.DataFrame:
    """Standardised mean differences before and after propensity weighting (|SMD| < 0.1 = balanced)."""
    xd = pd.get_dummies(x, dtype=float)
    xd = xd.fillna(xd.median())
    w = np.where(t == 1, 1 / e, 1 / (1 - e))
    rows = []
    for col in xd.columns:
        v = xd[col].to_numpy()
        sd = np.sqrt((v[t == 1].var() + v[t == 0].var()) / 2) or 1.0
        before = (v[t == 1].mean() - v[t == 0].mean()) / sd
        after = (np.average(v[t == 1], weights=w[t == 1]) - np.average(v[t == 0], weights=w[t == 0])) / sd
        rows.append({"covariate": col, "smd_before": before, "smd_after": after})
    return pd.DataFrame(rows).sort_values("smd_before", key=np.abs, ascending=False)


def part_a(df, truth, seeds) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    t, y = df[TREATMENT].astype(int).to_numpy(), df[OUTCOME].to_numpy()
    x = design(df)
    true_log = float(np.log1p(truth["true_uplift"]).mean())

    res = {"naive": ate.naive(t, y), "regression": ate.regression(x, t, y)}
    runs = {"ipw": [], "aipw": [], "dml": [], "aipw_oracle": []}
    x_oracle = design(df.assign(**truth[["wealth_index", "engagement"]].to_dict("series")),
                      extra=("wealth_index", "engagement"))
    nu0 = None
    for s in range(seeds):
        nu = cross_fit(x, t, y, seed=s)
        nu0 = nu0 or nu
        runs["ipw"].append(ate.ipw(nu, t, y))
        runs["aipw"].append(ate.aipw(nu, t, y))
        runs["dml"].append(ate.dml_plr(nu, t, y))
        runs["aipw_oracle"].append(ate.aipw(cross_fit(x_oracle, t, y, seed=s), t, y))
    for k, v in runs.items():
        res[k] = ate.median_over_seeds(v)
    for r in res.values():
        r["bias_pct_points"] = (r["pct_effect"] - float(np.expm1(true_log))) * 100
        r["ci_covers_truth"] = bool(r["ci_low"] <= true_log <= r["ci_high"]) if np.isfinite(r["se"]) else None
    res["truth"] = {"log_effect": true_log, "pct_effect": float(np.expm1(true_log))}

    overlap = pd.DataFrame({"propensity": nu0.e, "visited": t.astype(bool)})
    balance = balance_table(x, t, nu0.e)
    return res, overlap, balance


def part_b_c(df, truth, seeds) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    is_test = (df["date"] >= TEST_START).to_numpy()
    tr, te = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    tru_te = truth[is_test].reset_index(drop=True)
    xtr, xte = design(tr), design(te)
    ttr, ytr = tr[TREATMENT].astype(int).to_numpy(), tr[OUTCOME].to_numpy()
    true_cate = np.log1p(tru_te["true_uplift"].to_numpy())
    true_gain = (tru_te["y0_no_visit"] * tru_te["true_uplift"]).to_numpy()   # extra euros if invited

    # Data-only evaluation on the test year: DR scores from models fitted within the test year.
    tte, yte = te[TREATMENT].astype(int).to_numpy(), te[OUTCOME].to_numpy()
    dr_test = dr_pseudo_outcome(cross_fit(xte, tte, yte, seed=0), tte, yte)

    rows, curves, est_curves = [], {}, {}
    coefs = None
    for s in range(seeds):
        # Expected spend WITHOUT a visit (same model for every ranking, so only the uplift differs).
        spend0 = lgb.LGBMRegressor(**{**LGBM_PARAMS, "random_state": s}).fit(xtr[ttr == 0], ytr[ttr == 0])
        log_spend0 = spend0.predict(xte)
        strategies = {"Predicted spend (invite big spenders)": log_spend0}
        for learner in all_learners():
            learner.fit(xtr, ttr, ytr, seed=s)
            tau = learner.predict(xte)
            rows.append({"seed": s, "model": learner.name,
                         "pehe": float(np.sqrt(np.mean((tau - true_cate) ** 2))),
                         "spearman_with_truth": float(spearmanr(tau, true_cate)[0]),
                         "mean_uplift_pct": float(np.expm1(tau.mean())),
                         "gain_eur_top20": gain_at(euro_uplift_score(log_spend0, tau), true_gain, TARGET_SHARE)})
            strategies[f"Uplift model: {learner.name}"] = euro_uplift_score(log_spend0, tau)
            if s == 0 and isinstance(learner, DRLearner) and learner.final == "ridge":
                coefs = learner.coefficients()
                best_tau, best_score = tau, euro_uplift_score(log_spend0, tau)
        rows.append({"seed": s, "model": "Predicted spend (invite big spenders)",
                     "gain_eur_top20": gain_at(log_spend0, true_gain, TARGET_SHARE)})
        if s == 0:
            for name, score in strategies.items():
                curves[name] = targeting_curve(score, true_gain, SHARES)
            curves["Oracle (perfect knowledge)"] = targeting_curve(true_gain, true_gain, SHARES)
            curves["Random"] = true_gain.mean() * np.round(SHARES * len(true_gain))
            est_curves["DR-learner (ridge)"] = estimated_uplift_curve(best_tau, dr_test, SHARES)
            est_curves["Random"] = np.full(len(SHARES), dr_test.mean())
            est_curves["True uplift, same ranking"] = estimated_uplift_curve(best_tau, true_cate, SHARES)

    # Oracle experiment: add the hidden taste to the ridge DR-learner (what step 4 could at best add).
    xtr_t = xtr.assign(taste_art_heritage=truth.loc[~is_test, "taste_art_heritage"].to_numpy())
    xte_t = xte.assign(taste_art_heritage=tru_te["taste_art_heritage"].to_numpy())
    taste_gain, taste_rank = [], []
    for s in range(seeds):
        spend0 = lgb.LGBMRegressor(**{**LGBM_PARAMS, "random_state": s}).fit(xtr[ttr == 0], ytr[ttr == 0])
        tau = DRLearner("ridge").fit(xtr_t, ttr, ytr, seed=s).predict(xte_t)
        taste_gain.append(gain_at(euro_uplift_score(spend0.predict(xte), tau), true_gain, TARGET_SHARE))
        taste_rank.append(float(spearmanr(tau, true_cate)[0]))

    per_seed = pd.DataFrame(rows)
    summary = {
        "test_orders": int(len(te)),
        "target_share": TARGET_SHARE,
        "true_uplift_sd_log": float(true_cate.std()),
        "gain_eur_top20": {
            "random": random_gain(true_gain, TARGET_SHARE),
            "oracle": gain_at(true_gain, true_gain, TARGET_SHARE),
            **per_seed.groupby("model")["gain_eur_top20"].mean().to_dict(),
            "DR-learner (ridge) + hidden taste [oracle]": float(np.mean(taste_gain)),
        },
        "dr_ridge_plus_taste_spearman": float(np.mean(taste_rank)),
    }
    curves_df = pd.DataFrame({"share": SHARES, **curves})
    est_df = pd.DataFrame({"share": SHARES, **est_curves})

    # The deliverable an advisor would see: who to invite next, and why.
    invite = te[["commission_id", "client_id", "date", "region", "model", "wealth_tier", "is_first_bespoke",
                 "is_collector"]].copy()
    invite["expected_spend_no_visit_eur"] = np.exp(log_spend0).round(-2)
    invite["uplift_pct"] = (np.expm1(best_tau) * 100).round(1)
    invite["expected_extra_eur"] = best_score.round(-2)
    invite = invite.sort_values("expected_extra_eur", ascending=False).head(int(TARGET_SHARE * len(te)))
    return summary, per_seed, curves_df, est_df, coefs, invite


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/inn_on_wheels.duckdb")
    ap.add_argument("--out", default="reports/step3")
    ap.add_argument("--seeds", type=int, default=5, help="cross-fitting repetitions")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df, truth = load(args.db)
    print(f"{len(df):,} commissions, {df[TREATMENT].mean():.0%} with a private-office visit")

    print("Part A: average effect of a visit")
    a, overlap, balance = part_a(df, truth, args.seeds)
    for k in ["naive", "regression", "ipw", "aipw", "dml", "aipw_oracle"]:
        r = a[k]
        ci = f"[{r['pct_ci_low']:+.1%}, {r['pct_ci_high']:+.1%}]" if np.isfinite(r["se"]) else ""
        print(f"  {k:<12} {r['pct_effect']:+.1%} {ci:<20} covers truth: {r['ci_covers_truth']}")
    print(f"  {'truth':<12} {a['truth']['pct_effect']:+.1%}")

    print("Part B/C: uplift models and targeting")
    summary, per_seed, curves, est, coefs, invite = part_b_c(df, truth, args.seeds)
    agg = per_seed.dropna(subset=["pehe"]).groupby("model")[["pehe", "spearman_with_truth"]].mean()
    print(agg.round(3).to_string())
    for k, v in summary["gain_eur_top20"].items():
        print(f"  invite top 20% by {k:<45} -> EUR {v / 1e6:5.2f}M extra")

    (out / "metrics.json").write_text(json.dumps({"ate": a, "uplift": summary}, indent=2), encoding="utf-8")
    overlap.to_csv(out / "propensity_overlap.csv", index=False)
    balance.to_csv(out / "balance.csv", index=False)
    per_seed.to_csv(out / "uplift_models_per_seed.csv", index=False)
    curves.to_csv(out / "targeting_curves.csv", index=False)
    est.to_csv(out / "estimated_uplift_curve.csv", index=False)
    coefs.rename("coefficient").to_csv(out / "dr_ridge_coefficients.csv")
    invite.to_csv(out / "invite_list_top20.csv", index=False)
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()
