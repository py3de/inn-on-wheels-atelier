"""Step 2: predict bespoke spend with honest uncertainty.

    python -m atelier.step2            # full run (~3-5 min)
    python -m atelier.step2 --quick    # fewer learning-curve runs (~1 min)

Writes everything to reports/step2/ (metrics, learning curve, coverage tables, Bayesian summaries).
The notebook notebooks/02_spend_models.ipynb turns those files into charts.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .features import build_features, time_split
from .models.baselines import LGBMModel, RidgeModel
from .models.bayes import HierarchicalBayesModel
from .models.conformal import SplitConformal, coverage

ALPHA = 0.1  # 90% intervals


def point_metrics(y: np.ndarray, y_log: np.ndarray, pred_log: np.ndarray, pred_mean: np.ndarray) -> dict:
    ape = np.abs(pred_mean - y) / y
    return {
        "rmsle": float(np.sqrt(np.mean((y_log - pred_log) ** 2))),
        "mae_eur": float(np.mean(np.abs(pred_mean - y))),
        "median_ape": float(np.median(ape)),
    }


def interval_metrics(y, lo, hi) -> dict:
    return {"coverage_90": coverage(y, lo, hi), "median_width_eur": float(np.median(hi - lo))}


def run_main_comparison(train, calib, test, bayes_kw) -> tuple[dict, pd.DataFrame, pd.DataFrame, HierarchicalBayesModel]:
    results, cov_rows, preds = {}, [], test[["commission_id", "date", "region", "model", "wealth_tier",
                                              "bespoke_value"]].copy()
    y, ylog = test["bespoke_value"].to_numpy(), test["log_value"].to_numpy()
    bayes = None
    for model in [RidgeModel(), LGBMModel(), HierarchicalBayesModel(**bayes_kw)]:
        t0 = time.time()
        model.fit(train)
        fit_s = time.time() - t0
        p_log, p_mean = model.predict_log(test), model.predict_mean(test)
        r = {"fit_seconds": fit_s, **point_metrics(y, ylog, p_log, p_mean)}

        # Conformal: one width for everyone, and one width per wealth tier (Mondrian).
        cp = SplitConformal(ALPHA).fit(calib["log_value"], model.predict_log(calib), groups=calib["wealth_tier"])
        lo, hi = cp.interval(p_log)
        r["conformal"] = interval_metrics(y, lo, hi)
        lo_g, hi_g = cp.interval(p_log, groups=test["wealth_tier"])
        r["conformal_by_tier"] = interval_metrics(y, lo_g, hi_g)
        for tier in sorted(test["wealth_tier"].unique()):
            m = (test["wealth_tier"] == tier).to_numpy()
            cov_rows.append({"model": model.name, "tier": tier, "n": int(m.sum()),
                             "coverage_one_width": coverage(y[m], lo[m], hi[m]),
                             "coverage_width_per_tier": coverage(y[m], lo_g[m], hi_g[m]),
                             "median_width_one": float(np.median(hi[m] - lo[m])),
                             "median_width_per_tier": float(np.median(hi_g[m] - lo_g[m]))})

        preds[f"{model.name}_pred"] = p_mean
        preds[f"{model.name}_lo"], preds[f"{model.name}_hi"] = lo, hi

        if isinstance(model, HierarchicalBayesModel):
            blo, bhi = model.predictive_interval(test, ALPHA)
            r["bayes_posterior_interval"] = interval_metrics(y, blo, bhi)
            preds["bayes_post_lo"], preds["bayes_post_hi"] = blo, bhi
            bayes = model
        results[model.name] = r
        print(f"  {model.name:<20} RMSLE {r['rmsle']:.4f}  MAE EUR {r['mae_eur']:>9,.0f}  "
              f"90% coverage {r['conformal']['coverage_90']:.3f}  ({fit_s:.1f}s)")
    return results, pd.DataFrame(cov_rows), preds, bayes


def run_learning_curve(train, test, fractions, seeds, bayes_kw) -> pd.DataFrame:
    """Same test set, less and less training data: which model degrades most gracefully?"""
    rows = []
    for frac in fractions:
        for seed in range(seeds):
            sub = train.sample(frac=frac, random_state=seed) if frac < 1 else train
            for model in [RidgeModel(), LGBMModel(seed), HierarchicalBayesModel(**{**bayes_kw, "seed": seed})]:
                model.fit(sub)
                p = model.predict_log(test)
                rows.append({"fraction": frac, "n_train": len(sub), "seed": seed, "model": model.name,
                             "rmsle": float(np.sqrt(np.mean((test["log_value"] - p) ** 2)))})
            if frac == 1:
                break  # full data: no resampling, one run is enough
        print(f"  learning curve: {frac:>5.0%} of training data done")
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/inn_on_wheels.duckdb")
    ap.add_argument("--out", default="reports/step2")
    ap.add_argument("--quick", action="store_true", help="fewer learning-curve runs")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = build_features(args.db)
    train, calib, test = time_split(df)
    print(f"Train {len(train):,} (2022-2024) | calibration {len(calib):,} (2025 H1) | test {len(test):,} (2025-07 to 2026-06)")

    print("Main comparison:")
    results, cov_tier, preds, bayes = run_main_comparison(train, calib, test, dict(draws=1000, tune=1000, chains=4))

    # The private-office coefficient: what a "control for everything we can see" model concludes.
    i = bayes.feature_names_.index("via_private_office")
    b = bayes.post_["beta"][:, i]
    results["private_office_coefficient"] = {
        "effect_mean": float(np.exp(b).mean() - 1),
        "effect_90_low": float(np.exp(np.quantile(b, 0.05)) - 1),
        "effect_90_high": float(np.exp(np.quantile(b, 0.95)) - 1),
        "note": "Adjusted for observed features only. Compare with the true effect in step 3.",
    }
    summ = bayes.summary()
    results["bayes_diagnostics"] = {"max_r_hat": float(summ["r_hat"].max()),
                                    "min_ess_bulk": float(summ["ess_bulk"].min()),
                                    "divergences": int(bayes.idata_.sample_stats["diverging"].sum())}
    results["split_sizes"] = {"train": len(train), "calibration": len(calib), "test": len(test)}

    print("Learning curve:")
    fractions = [0.03, 0.12, 0.5, 1.0] if args.quick else [0.03, 0.06, 0.12, 0.25, 0.5, 1.0]
    lc = run_learning_curve(train, test, fractions, seeds=2 if args.quick else 3,
                            bayes_kw=dict(draws=500, tune=500, chains=2))

    (out / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lc.to_csv(out / "learning_curve.csv", index=False)
    cov_tier.to_csv(out / "coverage_by_tier.csv", index=False)
    preds.to_csv(out / "test_predictions.csv", index=False)
    summ.to_csv(out / "bayes_summary.csv")
    bayes.group_effects().to_csv(out / "bayes_group_effects.csv", index=False)
    print(f"Saved results to {out}/")

    if args.mlflow:
        import mlflow

        mlflow.set_experiment("inn-on-wheels-step2")
        for name in ["ridge", "lightgbm", "hierarchical_bayes"]:
            with mlflow.start_run(run_name=name):
                r = results[name]
                mlflow.log_metrics({"rmsle": r["rmsle"], "mae_eur": r["mae_eur"],
                                    "coverage_90": r["conformal"]["coverage_90"],
                                    "median_width_eur": r["conformal"]["median_width_eur"]})
        print("Logged to MLflow")


if __name__ == "__main__":
    main()
