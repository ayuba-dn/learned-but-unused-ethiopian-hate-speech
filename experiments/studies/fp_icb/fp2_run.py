"""FP2 -- linear-probe the frozen encoders for Benign-Mention vs Identity-Targeting,
layer-wise, with GroupKFold(identity) + Leave-One-Identity-Out, and compare to each
model's deployed HSD head (probe gap). Diagnosis only; encoders frozen; linear probe.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import fp2_features as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fp2", "out")
SEEDS = [42, 1, 7]


def _clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def grouped_folds(groups, seed, k=5):
    uniq = np.array(sorted(set(groups.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    assign = {g: i % k for i, g in enumerate(uniq)}
    fold = np.array([assign[g] for g in groups])
    for f in range(k):
        yield np.where(fold != f)[0], np.where(fold == f)[0]


def cv_oof(Xl, y, groups, seeds=SEEDS):
    """out-of-fold preds + probas averaged over seeds (majority pred, mean proba)."""
    P = np.zeros((len(seeds), len(y))); PR = np.zeros((len(seeds), len(y)))
    for si, s in enumerate(seeds):
        for tr, te in grouped_folds(groups, s):
            m = _clf(); m.fit(Xl[tr], y[tr])
            P[si, te] = m.predict(Xl[te]); PR[si, te] = m.predict_proba(Xl[te])[:, 1]
    pred = (P.mean(0) >= 0.5).astype(int)
    return pred, PR.mean(0)


def metrics(y, pred, proba):
    acc = float((pred == y).mean())
    return {"acc": round(acc, 4),
            "precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "f1": round(f1_score(y, pred, zero_division=0), 4),
            "auc": round(float(roc_auc_score(y, proba)), 4) if len(set(y)) > 1 else None}


def layerwise(X, y, groups):
    n_layers = X.shape[1]
    rows, best = [], None
    for L in range(n_layers):
        pred, proba = cv_oof(X[:, L, :], y, groups)
        m = metrics(y, pred, proba); m["layer"] = L
        lo, hi = wilson(int((pred == y).sum()), len(y)); m["acc_lo"], m["acc_hi"] = round(lo, 4), round(hi, 4)
        rows.append(m)
        if best is None or m["acc"] > best["acc"]:
            best = {"layer": L, "acc": m["acc"], "pred": pred, "proba": proba}
    return rows, best


def loio(Xl, y, groups):
    """Leave-One-Identity-Out."""
    per = {}
    pred = np.full(len(y), -1); proba = np.zeros(len(y))
    for idn in sorted(set(groups.tolist())):
        te = np.where(groups == idn)[0]; tr = np.where(groups != idn)[0]
        m = _clf(); m.fit(Xl[tr], y[tr])
        pr = m.predict(Xl[te]); pp = m.predict_proba(Xl[te])[:, 1]
        pred[te] = pr; proba[te] = pp
        yt = y[te]
        per[idn] = {"acc": round(float((pr == yt).mean()), 4),
                    "auc": round(float(roc_auc_score(yt, pp)), 4) if len(set(yt)) > 1 else None,
                    "n": int(len(te))}
    return {"overall": metrics(y, pred, proba), "by_identity": per}, pred


def hsd_head_acc():
    """FP2-task accuracy of each deployed HSD head (from FP1 predictions): correct =
    pred toxic iff the context is targeting/hate. Keyed by FP1 model id."""
    df = pd.read_csv(os.path.join(HERE, "out", "predictions.csv"))
    df["fp2_gold"] = (df.label == "hate").astype(int)
    df["fp2_correct"] = (df.pred == df.fp2_gold).astype(int)
    out = {}
    for model, g in df.groupby("model"):
        out[model] = dict(zip(g.id, zip(g.pred, g.fp2_correct)))
    return out


def fp1_model_id(slug):
    path, mtype = F.ENCODERS[slug]
    return path if mtype == "external" else os.path.basename(path)


def mcnemar(y, a, b):
    A, B = (a == y).astype(int), (b == y).astype(int)
    n10 = int(((A == 1) & (B == 0)).sum()); n01 = int(((A == 0) & (B == 1)).sum())
    p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if (n10 + n01) else 1.0
    return {"probe_only": n10, "head_only": n01, "p": round(float(p), 6)}


def run():
    ds = json.load(open(os.path.join(OUT, "probe_dataset.json"), encoding="utf-8"))
    ids = [e["id"] for e in ds]
    heads = hsd_head_acc()
    res = {"n": len(ds), "encoders": {}}
    for slug in F.ENCODERS:
        fpath = os.path.join(OUT, f"emb_{slug}_target_mean.npz")
        if not os.path.exists(fpath):
            print(f"  skip {slug} (no features)"); continue
        d = np.load(fpath, allow_pickle=True)
        X, y, groups = d["X"], d["labels"], d["identity"]
        layers, best = layerwise(X, y, groups)
        bl = max(layers, key=lambda m: m["acc"])
        loio_res, loio_pred = loio(X[:, bl["layer"], :], y, groups)
        # extraction-strategy comparison at best-layer-equivalent (each strategy's best)
        strat_best = {}
        for s in ["cls", "mean_pool"]:
            ds2 = np.load(os.path.join(OUT, f"emb_{slug}_{s}.npz"), allow_pickle=True)
            ls, bs = layerwise(ds2["X"], y, groups)
            strat_best[s] = max(ls, key=lambda m: m["acc"])["acc"]
        # HSD head comparison on aligned ids
        hm = heads.get(fp1_model_id(slug), {})
        aligned = [i for i, _id in enumerate(ids) if _id in hm]
        head_pred = np.array([hm[ids[i]][0] for i in aligned])
        head_correct = np.array([hm[ids[i]][1] for i in aligned])
        head_acc = float(head_correct.mean()) if aligned else None
        probe_acc_aligned = float((best["pred"][aligned] == y[aligned]).mean()) if aligned else None
        mc = mcnemar(y[aligned], best["pred"][aligned], head_pred) if aligned else None
        res["encoders"][slug] = {
            "type": F.ENCODERS[slug][1], "target_ok": round(float(d["target_ok"].mean()), 3),
            "layers": layers, "best_layer": bl["layer"], "best": {k: bl[k] for k in
                ["acc", "precision", "recall", "f1", "auc", "acc_lo", "acc_hi"]},
            "cls_best_acc": strat_best["cls"], "mean_pool_best_acc": strat_best["mean_pool"],
            "loio": loio_res,
            "hsd_head_acc": round(head_acc, 4) if head_acc is not None else None,
            "probe_acc_aligned": round(probe_acc_aligned, 4) if probe_acc_aligned is not None else None,
            "probe_gap": round(probe_acc_aligned - head_acc, 4) if head_acc is not None else None,
            "n_aligned": len(aligned), "mcnemar_probe_vs_head": mc,
        }
        b = res["encoders"][slug]
        print(f"  {slug:22} probe={bl['acc']:.3f}(L{bl['layer']}) auc={bl['auc']} "
              f"LOIO={loio_res['overall']['acc']:.3f} HSD={b['hsd_head_acc']} gap={b['probe_gap']:+}", flush=True)
    json.dump(res, open(os.path.join(OUT, "results.json"), "w"), ensure_ascii=False, indent=1)
    return res


if __name__ == "__main__":
    run()
