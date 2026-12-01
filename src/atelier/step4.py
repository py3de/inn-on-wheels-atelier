"""Step 4: client taste from advisor notes.

    python -m atelier.step4                 # ~1-2 min
    python -m atelier.step4 --embedder st   # use a sentence-transformer instead (if installed)

1. Redact personal data (names, phone numbers) and measure how much slips through.
2. Embed notes and detect their taste theme: zero-shot (no labels) vs supervised (with N labels),
   tested on wording the models have never seen.
3. Build a taste profile per client and compare it with the hidden true taste.
4. Add the taste to the step 3 uplift model: does it improve whom we invite?
5. Suggest bespoke design ideas per client, with the supporting (redacted) note as evidence.

Hidden tables are used ONLY to grade results. Output: reports/step4/.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .causal.cate import DRLearner
from .causal.nuisance import LGBM_PARAMS, OUTCOME, TREATMENT, design
from .causal.policy import euro_uplift_score, gain_at
from .nlp.classify import THEMES, EmbeddingClassifier, TfidfClassifier, ZeroShotClassifier, predict_label
from .nlp.embed import get_embedder
from .nlp.pii import redact
from .nlp.recommend import load_catalogue, recommend
from .step3 import TARGET_SHARE, TEST_START
from .step3 import load as load_step3

LABEL_BUDGETS = [30, 120, 600, 3000]


def load_notes(db: str) -> pd.DataFrame:
    con = duckdb.connect(db, read_only=True)
    try:
        notes = con.execute("SELECT * FROM main.advisor_notes ORDER BY note_id").df()
        hidden = con.execute("SELECT * FROM hidden.ground_truth_notes").df()
    finally:
        con.close()
    notes["date"] = pd.to_datetime(notes["date"])
    return notes, notes[["note_id"]].merge(hidden, on="note_id", how="left")


# ---------------------------------------------------------------- 1. PII
def pii_report(raw: pd.Series, red: pd.Series, truth: pd.DataFrame) -> dict:
    def leaked(text, kind, value):
        if kind == "phone":
            return re.sub(r"\D", "", value)[-7:] in re.sub(r"\D", "", text)
        return any(re.search(rf"\b{re.escape(part)}\b", text) for part in value.split())

    has = truth["pii_type"].notna().to_numpy()
    leaks = {}
    for kind in ["name", "phone"]:
        m = (truth["pii_type"] == kind).to_numpy()
        leaks[kind] = float(np.mean([leaked(t, kind, v) for t, v in zip(red[m], truth.loc[m, "pii_value"])]))
    return {"notes": int(len(raw)), "notes_with_pii": int(has.sum()), "leak_rate": leaks,
            "over_redaction_rate": float((raw[~has] != red[~has]).mean())}


# ---------------------------------------------------------------- 2. themes
def theme_benchmark(texts: list[str], vecs: np.ndarray, truth: pd.DataFrame, embedder, seeds: int = 3):
    """Train only on notes written with phrases 0-3; test on phrases 4-5 (wording never seen)."""
    y = truth["theme"].to_numpy()
    seen = (truth["phrase_id"] <= 3).to_numpy()
    unseen = ~seen
    t_unseen = [t for t, u in zip(texts, unseen) if u]

    zs = ZeroShotClassifier(embedder)
    p_zs = zs.predict_proba(vectors=vecs)
    rows = [{"method": zs.name, "labels": 0, "seed": 0,
             "acc_unseen_wording": accuracy_score(y[unseen], predict_label(p_zs[unseen])),
             "macro_f1_unseen_wording": f1_score(y[unseen], predict_label(p_zs[unseen]), average="macro")}]
    rng_idx = np.flatnonzero(seen)
    for n in LABEL_BUDGETS:
        for s in range(seeds):
            idx = np.random.default_rng(s).choice(rng_idx, n, replace=False)
            for clf in [TfidfClassifier(), EmbeddingClassifier(embedder)]:
                if isinstance(clf, TfidfClassifier):
                    clf.fit([texts[i] for i in idx], y[idx].tolist())
                    p = clf.predict_proba(t_unseen)
                else:
                    clf.fit(None, y[idx].tolist(), vectors=vecs[idx])
                    p = clf.predict_proba(vectors=vecs[unseen])
                rows.append({"method": clf.name, "labels": n, "seed": s,
                             "acc_unseen_wording": accuracy_score(y[unseen], predict_label(p)),
                             "macro_f1_unseen_wording": f1_score(y[unseen], predict_label(p), average="macro")})
    bench = pd.DataFrame(rows)
    cm = pd.DataFrame(confusion_matrix(y, predict_label(p_zs), labels=THEMES), index=THEMES, columns=THEMES)
    return bench, p_zs, cm, float(accuracy_score(y, predict_label(p_zs)))


# ---------------------------------------------------------------- 3. profiles
def client_profiles(notes: pd.DataFrame, probs: np.ndarray, truth_notes: pd.DataFrame, true_taste: pd.DataFrame):
    p = pd.DataFrame(probs, columns=[f"p_{t}" for t in THEMES])
    p["client_id"] = notes["client_id"].to_numpy()
    onehot = pd.get_dummies(truth_notes["theme"]).reindex(columns=THEMES, fill_value=0).astype(float)
    onehot.columns = [f"label_{t}" for t in THEMES]
    onehot["client_id"] = notes["client_id"].to_numpy()
    prof = p.groupby("client_id").mean().join(onehot.groupby("client_id").mean())
    prof["n_notes"] = notes.groupby("client_id").size()
    prof = prof.join(true_taste.set_index("client_id"))
    true_cols = [f"taste_{t}" for t in THEMES]
    dom_true = prof[true_cols].to_numpy().argmax(1)
    metrics = {
        "dominant_theme_accuracy": float(np.mean(prof[[f"p_{t}" for t in THEMES]].to_numpy().argmax(1) == dom_true)),
        "dominant_theme_accuracy_perfect_note_labels": float(np.mean(prof[[f"label_{t}" for t in THEMES]].to_numpy().argmax(1) == dom_true)),
        "corr_art_heritage": float(np.corrcoef(prof.p_art + prof.p_heritage, prof.taste_art + prof.taste_heritage)[0, 1]),
        "corr_art_heritage_perfect_note_labels": float(np.corrcoef(prof.label_art + prof.label_heritage,
                                                                   prof.taste_art + prof.taste_heritage)[0, 1]),
        "chance_dominant_theme": 1 / len(THEMES),
    }
    return prof, metrics


# ---------------------------------------------------------------- 4. uplift
def taste_before(df: pd.DataFrame, notes: pd.DataFrame, values: np.ndarray) -> pd.DataFrame:
    """Average art+heritage share over the client's notes written BEFORE each commission (no leakage)."""
    n = notes[["client_id", "date"]].rename(columns={"date": "note_date"}).assign(v=values)
    m = df[["commission_id", "client_id", "date"]].merge(n, on="client_id", how="left")
    m = m[m["note_date"] < m["date"]]
    agg = m.groupby("commission_id")["v"].agg(["mean", "size"])
    out = df[["commission_id"]].join(agg, on="commission_id")
    return out.rename(columns={"mean": "taste", "size": "n_notes_before"})


def uplift_with_taste(df, truth, notes, probs, truth_notes, seeds):
    is_test = (df["date"] >= TEST_START).to_numpy()
    tr, te = df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True)
    tt = truth[is_test].reset_index(drop=True)
    true_gain = (tt["y0_no_visit"] * tt["true_uplift"]).to_numpy()
    true_cate = np.log1p(tt["true_uplift"].to_numpy())
    ah_text = probs[:, THEMES.index("art")] + probs[:, THEMES.index("heritage")]
    ah_label = truth_notes["theme"].isin(["art", "heritage"]).astype(float).to_numpy()
    variants = {"CRM only (step 3)": None, "CRM + taste from notes": ah_text,
                "CRM + perfect note labels [oracle]": ah_label}
    rows = []
    ttr, ytr = tr[TREATMENT].astype(int).to_numpy(), tr[OUTCOME].to_numpy()
    for name, vals in variants.items():
        xtr, xte = design(tr), design(te)
        if vals is not None:
            f = taste_before(df, notes, vals)
            ftr, fte = f[~is_test].reset_index(drop=True), f[is_test].reset_index(drop=True)
            fill = ftr["taste"].mean()
            xtr = xtr.assign(taste=ftr["taste"].fillna(fill).to_numpy(), has_notes=ftr["n_notes_before"].notna().astype(int).to_numpy())
            xte = xte.assign(taste=fte["taste"].fillna(fill).to_numpy(), has_notes=fte["n_notes_before"].notna().astype(int).to_numpy())
        for s in range(seeds):
            spend = lgb.LGBMRegressor(**{**LGBM_PARAMS, "random_state": s}).fit(design(tr)[ttr == 0], ytr[ttr == 0])
            tau = DRLearner("ridge").fit(xtr, ttr, ytr, seed=s).predict(xte)
            rows.append({"variant": name, "seed": s,
                         "gain_eur_top20": gain_at(euro_uplift_score(spend.predict(design(te)), tau), true_gain, TARGET_SHARE),
                         "spearman_with_truth": float(spearmanr(tau, true_cate)[0])})
    share = float(taste_before(df, notes, ah_text)["n_notes_before"].notna().mean())
    return pd.DataFrame(rows), share


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/inn_on_wheels.duckdb")
    ap.add_argument("--out", default="reports/step4")
    ap.add_argument("--catalogue", default="config/bespoke_catalogue.yaml")
    ap.add_argument("--embedder", default="spacy", choices=["spacy", "st"])
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    notes, truth_notes = load_notes(args.db)
    print(f"{len(notes):,} advisor notes from {notes['client_id'].nunique():,} clients")

    print("1. Redacting personal data")
    notes["text_redacted"] = redact(notes["text"].tolist())
    pii = pii_report(notes["text"], notes["text_redacted"], truth_notes)
    print(f"   leak rate: names {pii['leak_rate']['name']:.2%}, phones {pii['leak_rate']['phone']:.2%} | "
          f"over-redaction {pii['over_redaction_rate']:.2%}")

    print("2. Detecting taste themes")
    embedder = get_embedder(args.embedder)
    texts = notes["text_redacted"].tolist()
    vecs = embedder.encode(texts)
    bench, probs, cm, zs_acc_all = theme_benchmark(texts, vecs, truth_notes, embedder)
    summ = bench.groupby(["method", "labels"])["acc_unseen_wording"].mean()
    print(summ.round(3).to_string())

    print("3. Client taste profiles")
    df, truth = load_step3(args.db)
    con = duckdb.connect(args.db, read_only=True)
    true_taste = con.execute("SELECT client_id, " + ", ".join(f"taste_{t}" for t in THEMES) +
                             " FROM hidden.ground_truth_clients").df()
    con.close()
    prof, prof_metrics = client_profiles(notes, probs, truth_notes, true_taste)
    print(f"   dominant theme right for {prof_metrics['dominant_theme_accuracy']:.0%} of clients "
          f"(perfect note labels: {prof_metrics['dominant_theme_accuracy_perfect_note_labels']:.0%}, chance 17%)")

    print("4. Does taste improve targeting?")
    upl, share_with_notes = uplift_with_taste(df, truth, notes, probs, truth_notes, args.seeds)
    upl_summary = upl.groupby("variant")[["gain_eur_top20", "spearman_with_truth"]].mean()
    print(upl_summary.round(3).to_string())

    print("5. Bespoke recommendations")
    catalogue = load_catalogue(args.catalogue)
    cat_vecs = embedder.encode((catalogue["title"] + ". " + catalogue["description"]).tolist())
    invite_path = Path("reports/step3/invite_list_top20.csv")
    clients = (pd.read_csv(invite_path)["client_id"].drop_duplicates().head(100).tolist()
               if invite_path.exists() else prof.sort_values("n_notes", ascending=False).index[:100].tolist())
    briefs = []
    for cid in clients:
        m = (notes["client_id"] == cid).to_numpy()
        if not m.any():
            continue
        cn = notes.loc[m, ["note_id", "text_redacted"]].rename(columns={"text_redacted": "text"})
        for rank, rec in enumerate(recommend(cn, vecs[m], probs[m], catalogue, cat_vecs), start=1):
            briefs.append({"client_id": cid, "rank": rank, **rec})
    briefs = pd.DataFrame(briefs)
    # Grade: is the recommended theme one of the client's two strongest TRUE themes?
    tt = true_taste.set_index("client_id")
    top2 = {c: set(np.array(THEMES)[np.argsort(-tt.loc[c, [f"taste_{t}" for t in THEMES]].to_numpy())[:2]]) for c in briefs["client_id"].unique()}
    briefs["theme_in_true_top2"] = [th in top2[c] for c, th in zip(briefs["client_id"], briefs["theme"])]
    print(f"   {len(briefs)} ideas for {briefs['client_id'].nunique()} invited clients; "
          f"{briefs['theme_in_true_top2'].mean():.0%} match one of the client's two strongest true themes")

    metrics = {
        "embedder": embedder.name,
        "pii": pii,
        "themes": {"zero_shot_accuracy_all_notes": zs_acc_all,
                   "accuracy_unseen_wording": {f"{m} | {n} labels": float(v) for (m, n), v in summ.items()}},
        "profiles": prof_metrics,
        "uplift": {"share_of_test_orders_with_prior_notes": share_with_notes,
                   **{k: {"gain_eur_top20": float(v.gain_eur_top20), "spearman_with_truth": float(v.spearman_with_truth)}
                      for k, v in upl_summary.iterrows()}},
        "recommendations": {"clients": int(briefs["client_id"].nunique()),
                            "theme_in_true_top2": float(briefs["theme_in_true_top2"].mean())},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    bench.to_csv(out / "theme_benchmark.csv", index=False)
    cm.to_csv(out / "zero_shot_confusion.csv")
    prof.reset_index().to_csv(out / "client_taste_profiles.csv", index=False)
    upl.to_csv(out / "uplift_with_taste.csv", index=False)
    briefs.to_csv(out / "advisor_briefs.csv", index=False)
    notes[["note_id", "client_id", "date", "text_redacted"]].head(200).to_csv(out / "redacted_notes_sample.csv", index=False)
    print(f"Saved results to {out}/")


if __name__ == "__main__":
    main()
