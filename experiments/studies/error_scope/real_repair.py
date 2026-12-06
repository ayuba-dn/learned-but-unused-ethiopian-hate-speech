"""Head-only repair with REAL supervision.

The CMCS repair (R) did not transfer to real posts. Here the same head (MLP-256 on the
same frozen deployed body) is retrained with real posts whose label the earlier triage
(gpt-5.4-mini, slur-free model-vs-gold disagreements) settled: hate -> 1, not_hate -> 0,
borderline dropped. Most of these are benign posts the deployed models over-flag.

Heads (3 seeds, seed-mean probability):
  B  : AfriHate train only (baseline, as in heads.py)
  T  : AfriHate train + triaged real posts from the TRAINING datasets
  Ts : same texts as T with the triage labels shuffled (domain-exposure control)
Folds: leave one public dataset out (EthioHate-am, EthioHate-or, uhhlt, TiALD, Oromo#7);
plus an ALL head trained on every triaged post, evaluated on our native-speaker labelled Telegram
posts (set "telegram"). Any text that
also occurs in an evaluation set is removed from training.
Thresholds: 10% FPR on AfriHate-test benign, per language (as in heads.py).
Optional LAMBDA (second argument): weight the real posts, class-balanced, so their total
weight is LAMBDA x the AfriHate total (limits drift from the AfriHate task).
Usage: python real_repair.py <slug> [LAMBDA]  -> enc/<slug>/real_repair[_wLAMBDA].json
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts.parquet, enc/<slug>/; default error_scope/).
sample.csv, adj/ and the encoder_pilot triage CSVs are static inputs and stay where they are.
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import analyze_free as af
import es_paths

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS, FPR = range(3), 0.10
TRIAGE = {"all_triaged_full.csv": "ethiohate", "uhhlt_all_triaged.csv": "uhhlt",
          "tiald_all_triaged.csv": "tiald", "oromo_all_triaged.csv": "oromo7"}


def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=seed, early_stopping=True)


def triage_table(t, slug=None):
    """Triaged posts -> (feature row, label, fold, ok_eval).
    Public duplicates (t.dup, e.g. EthioHate's copies of uhhlt posts) are dropped, so a post is in one
    fold only. ok_eval is False for posts in the encoder's own training data (es_paths.eval_ok): they may
    be trained on in other folds but are not scored when their fold is held out."""
    first = t.reset_index().drop_duplicates(["set", "k"]).set_index(["set", "k"])["index"]
    ok = es_paths.eval_ok(t, slug)
    dup = t["dup"].fillna(False).astype(bool).values if "dup" in t else np.zeros(len(t), bool)
    out = []
    for f, s in TRIAGE.items():
        d = pd.read_csv(os.path.join(af.EP, f))
        d = d[d.gpt.isin(["hate", "not_hate"])]
        d["k"] = d.text.astype(str).str.strip()
        d["idx"] = [first[(s, k)] for k in d.k]
        d["y"] = (d.gpt == "hate").astype(int)
        d["fold"] = s if s != "ethiohate" else "ethiohate-" + d.lang.str[:2]
        d = d[~dup[d.idx.values]]
        d["ok_eval"] = ok[d.idx.values]
        out.append(d[["idx", "k", "y", "fold", "error", "ok_eval"]])
    return pd.concat(out, ignore_index=True).drop_duplicates("k")


def thresholds(t, p):
    te = (t.set == "afri_test").values
    return {lg: float(np.quantile(p[te & (t.lang == lg).values & (t.gold == 0).values], 1 - FPR))
            for lg in t.lang.unique() if (te & (t.lang == lg).values).any()}


def fit_score(Xh, yh, X, w=None):
    return np.stack([mlp(s).fit(Xh, yh, sample_weight=w).predict_proba(X)[:, 1] for s in SEEDS]).mean(0)


def real_weights(n_afri, y_real, lam):
    """AfriHate rows weigh 1; real rows class-balanced, summing to lam * n_afri."""
    if lam is None:
        return None
    w = np.where(y_real == 1, 0.5 / max(y_real.sum(), 1), 0.5 / max((y_real == 0).sum(), 1)) * lam * n_afri
    return np.concatenate([np.ones(n_afri), w])


def heldout_metrics(tri, p, pred):
    y = tri.y.values
    r = {"n_hate": int(y.sum()), "n_benign": int((y == 0).sum())}
    r["flag_benign"] = round(float(pred[y == 0].mean()), 3)
    r["recall_hate"] = round(float(pred[y == 1].mean()), 3) if y.sum() else None
    r["auc"] = round(float(roc_auc_score(y, p)), 3) if 0 < y.sum() < len(y) else None
    return r


def election_metrics(t, preds, scores):
    """Weighted flag rate on panel non-hate / harmless, recall on panel hate, AUC; bootstrap CIs."""
    s = af.sample_with({"label_gpt_5_4.jsonl": "label", "label_gemini_3_1_pro.jsonl": "label"})
    s = s[(s.pool == "election") & s["label_gpt_5_4.jsonl"].notna() & s["label_gemini_3_1_pro.jsonl"].notna()]
    s["panel"] = np.where(s["label_gpt_5_4.jsonl"] == s["label_gemini_3_1_pro.jsonl"], s["label_gpt_5_4.jsonl"], "contested")
    pos = t.reset_index().set_index(["set", "row"])["index"]
    s["idx"] = [pos[(a, b)] for a, b in zip(s.set, s.row)]
    for h in preds:
        s[h] = preds[h][s.idx.values]
        s[h + "_p"] = scores[h][s.idx.values]
    out = {}
    for lg, g in s.groupby("lang"):
        if len(g) < 100:
            continue
        g = g.reset_index(drop=True)
        g["w"] = af.reweight(g, af.stratum_sizes("election", lg))
        r = {"n": len(g), "panel_counts": g.panel.value_counts().to_dict()}
        hate = lambda b: (b.panel == "hate").values
        nonhate = lambda b: ((b.panel != "contested") & (b.panel != "hate")).values
        harmless = lambda b: (b.panel == "harmless").values
        for h in preds:
            r[h] = {"flag_nonhate": af.wboot(g, lambda b, h=h: af.wmean(b[h].values, b.w.values, nonhate(b))),
                    "flag_harmless": af.wboot(g, lambda b, h=h: af.wmean(b[h].values, b.w.values, harmless(b))),
                    "recall_hate": af.wboot(g, lambda b, h=h: af.wmean(b[h].values, b.w.values, hate(b)))}
            ok = (g.panel != "contested").values
            if hate(g).sum() >= 5:
                r[h]["auc_hate_vs_nonhate"] = round(float(roc_auc_score(hate(g)[ok], g[h + "_p"].values[ok],
                                                                       sample_weight=g.w.values[ok])), 3)
        for a, b in (("T", "B"), ("T", "Ts")):
            if a in preds and b in preds:
                r[f"{a}-{b}"] = {
                    "flag_nonhate": af.wboot(g, lambda x: af.wmean(x[a].values, x.w.values, nonhate(x)) - af.wmean(x[b].values, x.w.values, nonhate(x))),
                    "flag_harmless": af.wboot(g, lambda x: af.wmean(x[a].values, x.w.values, harmless(x)) - af.wmean(x[b].values, x.w.values, harmless(x))),
                    "recall_hate": af.wboot(g, lambda x: af.wmean(x[a].values, x.w.values, hate(x)) - af.wmean(x[b].values, x.w.values, hate(x)))}
        out[lg] = r
    return out


def telegram_metrics(t, preds, scores, pairs=(("T", "B"), ("T", "Ts")), reps=1000):
    """Our native-speaker labelled Telegram posts (texts.parquet set "telegram", gold = toxic label).
    Per language: miss rate on toxic posts, flag rate on non-toxic posts (at each head's AfriHate
    10%-FPR threshold) and AUC; for each head pair, the difference with a bootstrap 95% CI
    (posts resampled within the language)."""
    g = t[t.set == "telegram"]
    rng_ = np.random.default_rng(13)
    out = {}
    for lg, gl in g.groupby("lang"):
        idx, y = gl.index.values, gl.gold.values.astype(int)
        def stats(ix, yy, h):
            p, pr = scores[h][ix], preds[h][ix]
            return {"miss_toxic": float(1 - pr[yy == 1].mean()) if (yy == 1).any() else float("nan"),
                    "flag_nontoxic": float(pr[yy == 0].mean()) if (yy == 0).any() else float("nan"),
                    "auc": float(roc_auc_score(yy, p)) if 0 < yy.sum() < len(yy) else float("nan")}
        r = {"n": int(len(y)), "n_toxic": int(y.sum())}
        for h in preds:
            r[h] = {k: round(v, 3) for k, v in stats(idx, y, h).items()}
        boots = [rng_.integers(0, len(y), len(y)) for _ in range(reps)]
        for a, b in pairs:
            if a in preds and b in preds:
                d = {}
                for k in ("miss_toxic", "flag_nontoxic", "auc"):
                    est = stats(idx, y, a)[k] - stats(idx, y, b)[k]
                    vals = [stats(idx[bi], y[bi], a)[k] - stats(idx[bi], y[bi], b)[k] for bi in boots]
                    vals = [v for v in vals if v == v]
                    d[k] = [round(est, 3)] + ([round(float(np.percentile(vals, q)), 3) for q in (2.5, 97.5)]
                                              if vals else [None, None])
                r[f"{a}-{b}"] = d
        out[lg] = r
    return out


def main(slug, lam=None):
    enc = es_paths.out("enc", slug)
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    t["k"] = t.text.str.strip()
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    tr = (t.set == "afri_train").values
    X = StandardScaler().fit(X[tr]).transform(X)
    Xa, ya = X[tr], t.gold.values[tr]
    tri = triage_table(t, slug)
    elec_k = set(t.loc[t.set.isin(["election", "telegram"]), "k"])   # never train on evaluation posts
    afri_test_k = set(t.loc[t.set == "afri_test", "k"])
    tri = tri[~tri.k.isin(elec_k | afri_test_k)]
    rng = np.random.default_rng(0)
    print(f"[{slug}] triaged posts usable: {len(tri)}", tri.groupby(["fold", "y"]).size().to_dict(), flush=True)

    res = {"slug": slug, "n_triaged": int(len(tri)), "folds": {}}
    pB = fit_score(Xa, ya, X)
    tB = thresholds(t, pB)
    predB = (pB >= t.lang.map(tB).values).astype(int)
    te = (t.set == "afri_test").values
    res["afri_test_auc"] = {"B": round(float(roc_auc_score(t.gold[te], pB[te])), 3)}

    for fold in sorted(tri.fold.unique()) + ["ALL"]:
        trn = tri[tri.fold != fold] if fold != "ALL" else tri
        Xt = np.vstack([Xa, X[trn.idx.values]])
        yT = np.concatenate([ya, trn.y.values])
        yS = np.concatenate([ya, rng.permutation(trn.y.values)])
        sc = {"B": pB, "T": fit_score(Xt, yT, X, real_weights(len(ya), trn.y.values, lam)),
              "Ts": fit_score(Xt, yS, X, real_weights(len(ya), yS[len(ya):], lam))}
        pr = {"B": predB}
        thr = {"B": tB}
        for h in ("T", "Ts"):
            thr[h] = thresholds(t, sc[h])
            pr[h] = (sc[h] >= t.lang.map(thr[h]).values).astype(int)
        r = {"n_train_real": int(len(trn)),
             "afri_test_auc": {h: round(float(roc_auc_score(t.gold[te], sc[h][te])), 3) for h in sc}}
        if fold != "ALL":
            ho = tri[(tri.fold == fold) & tri.ok_eval]
            r["heldout"] = {h: heldout_metrics(ho, sc[h][ho.idx.values], pr[h][ho.idx.values]) for h in sc}
        else:
            r["telegram"] = telegram_metrics(t, pr, sc)
        res["folds"][fold] = r
        print(f"[{slug}] fold {fold}:", json.dumps({k: v for k, v in r.items() if k != "telegram"}), flush=True)
        if fold == "ALL":
            print(f"[{slug}] telegram:", json.dumps(r["telegram"]), flush=True)
    res["lambda"] = lam
    name = "real_repair.json" if lam is None else f"real_repair_w{lam:g}.json"
    json.dump(res, open(os.path.join(enc, name), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else None)
