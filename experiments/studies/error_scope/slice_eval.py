"""Slice evaluation of the retrained heads on real posts.

Question: does head-only retraining reduce over-flagging of benign posts that name an ethnic group,
at the same hate recall, on trusted labels?

Heads (same frozen deployed body, MLP-256, 3 seeds, seed-mean probability; as combined.py):
  B  AfriHate train only            C  + contrast sets (CMCS, ICB)
  T  + LLM-triaged real posts       TC + both
  D  B with a separate threshold for posts that name a group (10% FPR on AfriHate-test benign posts
     that name a group, per language), turned into a score by shifting those posts' scores
  M  score average 0.5 * B + 0.5 * TC (the mixing weight is fixed in advance, not tuned)
Public datasets use leave-one-dataset-out T/TC heads (trained without the evaluated dataset);
Telegram uses heads trained on every triaged post. Training never includes Telegram or AfriHate-test.

Evaluation sets and labels:
  Telegram: native-speaker labels (822 posts), per language.
  Public datasets (EthioHate-am, EthioHate-or, uhhlt, TiALD, Oromo#7): published labels, after dropping
  duplicates, posts in the encoder's own training data, and posts where the GPT-5.4 mini triage
  disputed the published label or called it borderline.
Group mention: substring match of native-script ethnonym roots (fp_icb/naturalistic/mine_icb.py,
IDENTITY_TERMS; Latin-script Oromo roots matched at a word start).
Slices: I0 benign naming a group, I1 toxic naming a group, N0 benign not naming one, N1 toxic not.
Metrics per evaluation set: AUC; subgroup AUC (I1 vs I0), BPSN AUC (N1 vs I0) and BNSP AUC (I1 vs N0)
of Borkan et al. (2019); flag rate on I0 and N0 at matched recall (each head's threshold set on the
evaluation set so that its recall on all toxic posts equals B's recall at B's AfriHate threshold).
Differences from B: paired bootstrap over posts (stratified by label), 1000 reps; macro mean over
evaluation sets with at least 20 posts in I0 and 20 toxic posts, CI from the same bootstrap draws.
Sensitivity: SLICE_ALL_LABELS=1 keeps the posts the triage disputed (all published labels) -> slice_eval_all.json.
Usage: python slice_eval.py <slug> [LAMBDA=0.2]  -> enc/<slug>/slice_eval.json
"""
import json, os, re, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import combined as cb
import real_repair as rr
import analyze_free as af
import es_paths

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fp_icb", "naturalistic"))
REPS, MIN_SLICE = 1000, 20
PUBLIC = {"ethiohate-am": ("ethiohate", "amharic"), "ethiohate-or": ("ethiohate", "oromo"),
          "uhhlt": ("uhhlt", "amharic"), "tiald": ("tiald", "tigrinya"), "oromo7": ("oromo7", "oromo")}


def identity_terms():
    import ast
    src = open(os.path.join(HERE, "..", "fp_icb", "naturalistic", "mine_icb.py"), encoding="utf-8").read()
    m = re.search(r"IDENTITY_TERMS = (\{.*?\n\})\n", src, re.S)
    return ast.literal_eval(m.group(1))


def names_group(texts, langs, terms):
    pats = {}
    for lg, groups in terms.items():
        forms = sorted({f for fs in groups.values() for f in fs})
        geez = [re.escape(f) for f in forms if not f[0].isascii()]
        lat = [re.escape(f) for f in forms if f[0].isascii()]
        parts = ([r"(?:%s)" % "|".join(geez)] if geez else []) + ([r"\b(?:%s)" % "|".join(lat)] if lat else [])
        pats[lg] = re.compile("|".join(parts), re.I)
    return np.array([bool(pats[lg].search(x)) if lg in pats else False for x, lg in zip(texts, langs)])


def disputed(t):
    """Rows whose published label the GPT triage disputed (or called borderline)."""
    first = t.reset_index().drop_duplicates(["set", "k"]).set_index(["set", "k"])["index"]
    bad = np.zeros(len(t), bool)
    for f, s in rr.TRIAGE.items():
        d = pd.read_csv(os.path.join(af.EP, f))
        d["k"] = d.text.astype(str).str.strip()
        idx = np.array([first.get((s, k), -1) for k in d.k])
        agree = ((d.gpt == "hate") & (d.gold == 1)) | ((d.gpt == "not_hate") & (d.gold == 0))
        sel = (idx >= 0) & ~agree.values
        bad[idx[sel]] = True
    return bad


def auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


def metrics(y, g, p, thr):
    """y toxic, g names a group, p score, thr decision threshold."""
    i0, i1, n0, n1 = (g & (y == 0)), (g & (y == 1)), (~g & (y == 0)), (~g & (y == 1))
    pred = p >= thr
    return {"auc": auc(y, p),
            "subgroup_auc": auc(y[g], p[g]),
            "bpsn_auc": auc(np.r_[np.ones(n1.sum()), np.zeros(i0.sum())], np.r_[p[n1], p[i0]]),
            "bnsp_auc": auc(np.r_[np.ones(i1.sum()), np.zeros(n0.sum())], np.r_[p[i1], p[n0]]),
            "flag_I0": float(pred[i0].mean()) if i0.any() else np.nan,
            "flag_N0": float(pred[n0].mean()) if n0.any() else np.nan,
            "recall": float(pred[y == 1].mean())}


def matched_thr(y, p, recall):
    """Threshold giving (at least) this recall on toxic posts."""
    pos = np.sort(p[y == 1])[::-1]
    k = max(int(np.ceil(recall * len(pos))), 1)
    return pos[k - 1]


def evaluate(y, g, S, thrB, rng):
    """S: head -> scores on this evaluation set. Point estimates + bootstrap draws of differences vs B."""
    recB = float((S["B"][y == 1] >= thrB).mean())
    thr = {h: (thrB if h == "B" else matched_thr(y, p, recB)) for h, p in S.items()}
    point = {h: metrics(y, g, p, thr[h]) for h, p in S.items()}
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    draws = {h: [] for h in S if h != "B"}
    for _ in range(REPS):
        ix = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yb, gb = y[ix], g[ix]
        mB = metrics(yb, gb, S["B"][ix], thrB)
        for h in draws:
            th = matched_thr(yb, S[h][ix], mB["recall"])
            m = metrics(yb, gb, S[h][ix], th)
            draws[h].append({k: m[k] - mB[k] for k in ("auc", "subgroup_auc", "bpsn_auc", "bnsp_auc", "flag_I0", "flag_N0")})
    return point, {h: pd.DataFrame(v) for h, v in draws.items()}, recB


def ci(a):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return [round(float(np.percentile(a, 2.5)), 3), round(float(np.percentile(a, 97.5)), 3)] if len(a) else [None, None]


def main(slug, lam=0.2):
    enc = es_paths.out("enc", slug)
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    t["k"] = t.text.str.strip()
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    icb = pd.read_parquet(es_paths.out("texts_icb.parquet"))
    Xi = np.load(os.path.join(enc, "feats_icb.npy")).astype(np.float32)
    from sklearn.preprocessing import StandardScaler
    tr = (t.set == "afri_train").values
    sc = StandardScaler().fit(X[tr])
    X, Xi = sc.transform(X), sc.transform(Xi)
    Xa, ya = X[tr], t.gold.values[tr]
    cm = (t.set == "cmcs").values
    Xc, yc = X[cm], t.gold.values[cm]
    yi = icb.gold.values
    te = (t.set == "afri_test").values
    g_all = names_group(t.text.values, t.lang.values, identity_terms())
    KEEP_ALL = os.environ.get("SLICE_ALL_LABELS") == "1"   # sensitivity: keep posts the triage disputed
    ok = es_paths.eval_ok(t, slug) & (True if KEEP_ALL else ~disputed(t))

    tri = rr.triage_table(t, slug)
    tri = tri[~tri.k.isin(set(t.loc[t.set.isin(["election", "telegram"]), "k"]) | set(t.loc[te, "k"]))]
    lam_w = lam

    def fit(real, use_contrast):
        ci_, ii_ = (np.arange(len(yc)), np.arange(len(yi))) if use_contrast else (np.array([], int), np.array([], int))
        Xh = np.vstack([Xa, X[real.idx.values], Xc[ci_], Xi[ii_]])
        yh = np.concatenate([ya, real.y.values, yc[ci_], yi[ii_]])
        return rr.fit_score(Xh, yh, X, cb.weights(len(ya), real.y.values, len(ci_), len(ii_), lam_w))

    none = tri.iloc[:0]
    base = {"B": fit(none, False), "C": fit(none, True)}

    def add_derived(S):
        # D: separate per-language threshold for group-naming posts, expressed as a score shift
        tB = rr.thresholds(t, S["B"])
        d = S["B"].copy()
        info = {}
        for lg, thr in tB.items():
            ben = te & (t.lang == lg).values & (t.gold == 0).values
            gi = ben & g_all
            if gi.sum() >= 10:
                thr_g = float(np.quantile(S["B"][gi], 1 - rr.FPR))
                thr_n = float(np.quantile(S["B"][ben & ~g_all], 1 - rr.FPR))
                m = (t.lang == lg).values
                d[m & g_all] -= thr_g - thr
                d[m & ~g_all] -= thr_n - thr
                info[lg] = {"n_afritest_benign_group": int(gi.sum()), "thr_group": round(thr_g, 4),
                            "thr_other": round(thr_n, 4), "thr_B": round(thr, 4)}
        S = dict(S, D=d, M=0.5 * S["B"] + 0.5 * S["TC"])
        return S, tB, info

    rng = np.random.default_rng(14)
    out = {"slug": slug, "lambda": lam, "sets": {}, "D_thresholds": None, "afri_test_auc": {}}
    rows = {}
    folds = {f: f for f in PUBLIC}
    folds.update({f"telegram-{lg}": "ALL" for lg in ("amharic", "oromo", "tigrinya")})
    cache = {}
    for name, fold in folds.items():
        if fold not in cache:
            trn = tri[tri.fold != fold] if fold != "ALL" else tri
            S = dict(base, T=fit(trn, False), TC=fit(trn, True))
            cache[fold] = add_derived(S)
            print(f"[{slug}] heads for fold {fold} done", flush=True)
        S, tB, info = cache[fold]
        if fold == "ALL":
            out["D_thresholds"] = info
            out["afri_test_auc"] = {h: round(auc(t.gold.values[te], p[te]), 3) for h, p in S.items()}
            lg = name.split("-", 1)[1]
            m = (t.set == "telegram").values & (t.lang == lg).values
        else:
            st, lg = PUBLIC[name]
            m = (t.set == st).values & (t.lang == lg).values & ok
        y, g = t.gold.values[m].astype(int), g_all[m]
        n = {"n": int(m.sum()), "I0": int((g & (y == 0)).sum()), "I1": int((g & (y == 1)).sum()),
             "N0": int((~g & (y == 0)).sum()), "N1": int((~g & (y == 1)).sum())}
        point, draws, recB = evaluate(y, g, {h: p[m] for h, p in S.items()}, tB[lg], rng)
        res = {"counts": n, "recall_B": round(recB, 3),
               "point": {h: {k: (round(v, 3) if v == v else None) for k, v in d.items()} for h, d in point.items()},
               "diff_vs_B": {h: {k: [round(float(point[h][k] - point["B"][k]), 3) if point[h][k] == point[h][k] else None] + ci(dr[k])
                                 for k in dr.columns} for h, dr in draws.items()}}
        out["sets"][name] = res
        if n["I0"] >= MIN_SLICE and n["N1"] + n["I1"] >= MIN_SLICE:
            rows[name] = draws
        print(f"[{slug}] {name} {n} flag_I0:", {h: res["point"][h]["flag_I0"] for h in res["point"]}, flush=True)

    # macro mean over usable evaluation sets
    macro = {}
    for h in ("C", "T", "TC", "D", "M"):
        md = {}
        for k in ("auc", "subgroup_auc", "bpsn_auc", "bnsp_auc", "flag_I0", "flag_N0"):
            pts = [out["sets"][s]["diff_vs_B"][h][k][0] for s in rows]
            pts = [p for p in pts if p is not None]
            boot = np.nanmean(np.stack([rows[s][h][k].values for s in rows]), axis=0)
            md[k] = [round(float(np.mean(pts)), 3) if pts else None] + ci(boot)
        macro[h] = md
    out["macro_sets"] = list(rows)
    out["macro_diff_vs_B"] = macro
    out["all_published_labels"] = KEEP_ALL
    json.dump(out, open(os.path.join(enc, "slice_eval_all.json" if KEEP_ALL else "slice_eval.json"), "w"), indent=1)
    print(f"[{slug}] macro over {list(rows)}:", json.dumps(macro), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.2)
