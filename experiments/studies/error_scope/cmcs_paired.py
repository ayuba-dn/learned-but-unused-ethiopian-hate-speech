"""Paired tests on CMCS for the complementarity result (follow-up to combined.py).

Refits the four heads of combined.py exactly as there (same features, weights, seeds and folds)
and keeps per-item CMCS predictions (0.5 threshold), then runs exact McNemar tests:
B vs T (do real posts erode CMCS?), T vs TC and C vs TC. B and T are scored on all items;
C and TC on held-out words (grouped 5-fold CV), as in combined.py.
Usage: python cmcs_paired.py <slug> [LAMBDA=0.2]  -> enc/<slug>/cmcs_paired.json
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts.parquet, texts_icb.parquet, enc/<slug>/),
RP_DATA_DIR (CMCS probe_dataset.json; checked against texts.parquet by uid).
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import combined as cb
import es_paths
import real_repair as rr


def mcnemar(ca, cb_):
    """Exact McNemar on two boolean correctness vectors."""
    b, c = int((ca & ~cb_).sum()), int((~ca & cb_).sum())
    return {"a_only": b, "b_only": c, "p": float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0}


def main(slug, lam=0.2):
    enc = es_paths.out("enc", slug)
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    t["k"] = t.text.str.strip()
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    icb = pd.read_parquet(es_paths.out("texts_icb.parquet"))
    Xi = np.load(os.path.join(enc, "feats_icb.npy")).astype(np.float32)
    tr = (t.set == "afri_train").values
    sc = StandardScaler().fit(X[tr])
    X, Xi = sc.transform(X), sc.transform(Xi)
    Xa, ya = X[tr], t.gold.values[tr]
    cm = (t.set == "cmcs").values
    Xc, yc = X[cm], t.gold.values[cm]
    ex = json.load(open(cb.CMCS)); es_paths.check_cmcs_alignment(t[cm], ex)
    words = np.array([e["target_word"] for e in ex])
    yi = icb.gold.values
    te = (t.set == "afri_test").values
    tri = rr.triage_table(t)
    tri = tri[~tri.k.isin(set(t.loc[t.set == "election", "k"]) | set(t.loc[te, "k"]))]

    def fit(real, c_idx, i_idx):
        Xh = np.vstack([Xa, X[real.idx.values], Xc[c_idx], Xi[i_idx]])
        yh = np.concatenate([ya, real.y.values, yc[c_idx], yi[i_idx]])
        w = cb.weights(len(ya), real.y.values, len(c_idx), len(i_idx), lam)
        return rr.fit_score(Xh, yh, Xc, w)

    nil = np.array([], int)
    p = {"B": fit(tri.iloc[:0], nil, nil), "T": fit(tri, nil, nil)}
    cf = list(GroupKFold(5).split(Xc, yc, groups=words))
    idf = list(GroupKFold(5).split(Xi, yi, groups=icb.identity.values))
    for h, real in (("C", tri.iloc[:0]), ("TC", tri)):
        p[h] = np.zeros(len(yc))
        for (c_tr, c_te), (i_tr, _) in zip(cf, idf):
            p[h][c_te] = fit(real, c_tr, i_tr)[c_te]
    ok = {h: (v >= 0.5) == (yc == 1) for h, v in p.items()}
    res = {"slug": slug, "n": int(len(yc)), "acc": {h: round(float(v.mean()), 3) for h, v in ok.items()}}
    for a, b in (("B", "T"), ("T", "TC"), ("C", "TC"), ("B", "TC")):
        res[f"{a}_vs_{b}"] = mcnemar(ok[a], ok[b])
    print(json.dumps(res), flush=True)
    json.dump(res, open(os.path.join(enc, "cmcs_paired.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.2)
