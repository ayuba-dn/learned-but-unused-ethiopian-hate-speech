"""Contrast sets + real supervision together (follow-up to real_repair.py).

Do the two kinds of supervision help each other, or does one cost the other? Same frozen
deployed body and MLP-256 head as real_repair.py; four heads (3 seeds, seed-mean probability):
  B  : AfriHate train only
  C  : AfriHate + contrast sets (CMCS x30 as in heads.py; ICB at the same total weight)
  T  : AfriHate + triaged real posts (class-balanced, total weight LAMBDA x AfriHate)
  TC : AfriHate + real posts + contrast sets (same weights as T and C)
Evaluation
  Contrast sets, never trained on the test items: 5 folds, CMCS grouped by target word and
  ICB grouped by identity group (fold k holds out both). CMCS accuracy (0.5 threshold, as in
  the paper) and AUC; ICB benign false-positive rate and hate recall at the matched 10% FPR
  threshold, and AUC. B and T see no contrast data, so they are scored on all items.
  Real posts: as real_repair.py (leave-one-dataset-out AUC; ALL head on our native-labelled Telegram posts).
Thresholds: 10% FPR on AfriHate-test benign, per language.
Usage: python combined.py <slug> [LAMBDA=0.2]  -> enc/<slug>/combined.json
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts.parquet, texts_icb.parquet, enc/<slug>/),
RP_DATA_DIR (CMCS probe_dataset.json; must match texts.parquet -- checked by uid).
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import real_repair as rr

HERE = os.path.dirname(os.path.abspath(__file__))
import es_paths
K = 30  # CMCS oversampling factor (heads.py)
CMCS = es_paths.CMCS
N_ALL = {"cmcs": len(json.load(open(CMCS))),
         "icb": len(pd.read_parquet(es_paths.out("texts_icb.parquet"), columns=["uid"]))}


def weights(n_afri, y_real, n_cmcs, n_icb, lam):
    """Per-row weights for [AfriHate, real, CMCS, ICB] blocks (any block may be empty)."""
    w = [np.ones(n_afri)]
    if len(y_real):
        w.append(rr.real_weights(n_afri, y_real, lam)[n_afri:])
    w.append(np.full(n_cmcs, float(K)))
    # ICB total weight = CMCS total weight, using the full set sizes (256 / 1502 in the 128-pair paper run;
    # previously hard-coded, now read from the data so a larger CMCS keeps the same rule).
    w.append(np.full(n_icb, K * N_ALL["cmcs"] / N_ALL["icb"]))
    return np.concatenate(w)


def contrast_metrics(yc, pc, yi, pi, thr_i):
    pred_i = (pi >= thr_i).astype(int)
    return {"cmcs_acc": round(float(accuracy_score(yc, pc >= 0.5)), 3),
            "cmcs_auc": round(float(roc_auc_score(yc, pc)), 3),
            "icb_fpr_benign": round(float(pred_i[yi == 0].mean()), 3),
            "icb_recall_hate": round(float(pred_i[yi == 1].mean()), 3),
            "icb_auc": round(float(roc_auc_score(yi, pi)), 3)}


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
    ex = json.load(open(CMCS)); es_paths.check_cmcs_alignment(t[cm], ex)
    words = np.array([e["target_word"] for e in ex])
    yi = icb.gold.values
    te = (t.set == "afri_test").values

    tri = rr.triage_table(t, slug)
    tri = tri[~tri.k.isin(set(t.loc[t.set.isin(["election", "telegram"]), "k"]) | set(t.loc[te, "k"]))]
    print(f"[{slug}] real posts {len(tri)}, CMCS {len(yc)}, ICB {len(yi)}", flush=True)

    def fit(real, c_idx, i_idx, Xeval):
        Xh = np.vstack([Xa, X[real.idx.values], Xc[c_idx], Xi[i_idx]])
        yh = np.concatenate([ya, real.y.values, yc[c_idx], yi[i_idx]])
        w = weights(len(ya), real.y.values, len(c_idx), len(i_idx), lam)
        return rr.fit_score(Xh, yh, Xeval, w)

    none = tri.iloc[:0]
    allc, alli = np.arange(len(yc)), np.arange(len(yi))
    nil = np.array([], int)
    Xall = np.vstack([X, Xi])
    n = len(X)
    res = {"slug": slug, "lambda": lam, "n_real": int(len(tri)), "real": {}, "contrast": {}}

    # full-data heads: real-post evaluation and AfriHate AUC
    full = {"B": fit(none, nil, nil, Xall), "C": fit(none, allc, alli, Xall)}
    res["afri_test_auc"] = {}
    thr = {}
    for fold in sorted(tri.fold.unique()) + ["ALL"]:
        trn = tri[tri.fold != fold] if fold != "ALL" else tri
        sc_ = dict(full)
        sc_["T"] = fit(trn, nil, nil, Xall)
        sc_["TC"] = fit(trn, allc, alli, Xall)
        thr = {h: rr.thresholds(t, p[:n]) for h, p in sc_.items()}
        pr = {h: (p[:n] >= t.lang.map(thr[h]).values).astype(int) for h, p in sc_.items()}
        r = {"afri_test_auc": {h: round(float(roc_auc_score(t.gold[te], p[:n][te])), 3) for h, p in sc_.items()}}
        if fold != "ALL":
            ho = tri[(tri.fold == fold) & tri.ok_eval]
            r["heldout"] = {h: rr.heldout_metrics(ho, sc_[h][ho.idx.values], pr[h][ho.idx.values]) for h in sc_}
        else:
            r["telegram"] = rr.telegram_metrics(t, {h: pr[h] for h in sc_}, {h: p[:n] for h, p in sc_.items()},
                                                pairs=(("T", "B"), ("C", "B"), ("TC", "B"), ("TC", "T")))
            # B and T never see contrast data: score them on every contrast item
            for h in ("B", "T"):
                ti = icb.lang.map(thr[h]).values
                res["contrast"][h] = contrast_metrics(yc, sc_[h][:n][cm], yi, sc_[h][n:], ti)
        res["real"][fold] = r
        print(f"[{slug}] fold {fold}:", json.dumps({k: v for k, v in r.items() if k != "telegram"}), flush=True)
    res["afri_test_auc"] = res["real"]["ALL"]["afri_test_auc"]

    # C and TC on held-out contrast items (CMCS by word, ICB by identity group)
    cf = list(GroupKFold(5).split(Xc, yc, groups=words))
    idf = list(GroupKFold(5).split(Xi, yi, groups=icb.identity.values))
    for h, real in (("C", none), ("TC", tri)):
        pc, pi = np.zeros(len(yc)), np.zeros(len(yi))
        thr_i = np.zeros(len(yi))
        for (c_tr, c_te), (i_tr, i_te) in zip(cf, idf):
            p = fit(real, c_tr, i_tr, Xall)
            pc[c_te] = p[:n][cm][c_te]
            pi[i_te] = p[n:][i_te]
            thr_i[i_te] = icb.lang.iloc[i_te].map(rr.thresholds(t, p[:n])).values
        res["contrast"][h] = contrast_metrics(yc, pc, yi, pi, thr_i)
        print(f"[{slug}] contrast {h}:", res["contrast"][h], flush=True)
    print(f"[{slug}] contrast:", json.dumps(res["contrast"]), flush=True)
    json.dump(res, open(os.path.join(enc, "combined.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.2)
