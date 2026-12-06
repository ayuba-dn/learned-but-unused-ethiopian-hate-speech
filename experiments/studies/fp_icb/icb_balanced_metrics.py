"""C1 fix: ICB is imbalanced (1152 benign / 350 hostile; majority acc 0.767), so report
balanced accuracy and AUC for both the frozen-encoder probe and the deployed head.
Probe: grouped-by-identity 5-fold CV x 3 seeds (as fp2_run.py), at (a) the layer fp2
selected, (b) the last layer, (c) a nested layer choice (inner grouped CV on train only).
Head: deployed argmax pred and p_toxic from FP1 predictions.csv.
Paths (env, optional): ICB_PRED_DIR (predictions.csv), RP_OUT_DIR (icb_balanced_metrics.json).
"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import fp2_features as F
from fp2_run import OUT, HERE, cv_oof, grouped_folds, _clf, fp1_model_id

NESTED = "--nested" in sys.argv


def nested_oof(X, y, groups, seed=42, layers=None):
    layers = layers if layers is not None else list(range(X.shape[1]))
    proba = np.zeros(len(y)); chosen = []
    for tr, te in grouped_folds(groups, seed):
        best = None
        for L in layers:
            pp = np.zeros(len(tr))
            for itr, ite in grouped_folds(groups[tr], seed + 1, k=4):
                m = _clf(); m.fit(X[tr][itr, L], y[tr][itr]); pp[ite] = m.predict_proba(X[tr][ite, L])[:, 1]
            a = roc_auc_score(y[tr], pp)
            if best is None or a > best[1]:
                best = (L, a)
        m = _clf(); m.fit(X[tr, best[0]], y[tr]); proba[te] = m.predict_proba(X[te, best[0]])[:, 1]
        chosen.append(best[0])
    return proba, chosen


def main():
    res_fp2 = json.load(open(os.path.join(OUT, "results.json")))["encoders"]
    # Pipeline step: head predictions from the release (ICB_PRED_DIR) and output to RP_OUT_DIR,
    # starting empty there; frozen-encoder features stay in fp2/out (ICB and encoders unchanged).
    pr = pd.read_csv(os.path.join(os.environ.get("ICB_PRED_DIR") or os.path.join(HERE, "out"), "predictions.csv"))
    pr["g"] = (pr.label == "hate").astype(int)
    out_path = os.path.join(os.environ.get("RP_OUT_DIR") or OUT, "icb_balanced_metrics.json")
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for slug in F.ENCODERS:
        d = np.load(os.path.join(OUT, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        X, y, groups, ids = d["X"], d["labels"].astype(int), d["identity"], d["ids"]
        r = out.get(slug, {})
        # probe on the same sentences as the head (externals: their own languages only)
        hid = set(pr[pr.model == fp1_model_id(slug)].id)
        keep = np.array([i in hid for i in ids])
        X, y, groups, ids = X[keep], y[keep], groups[keep], ids[keep]
        if r.get("n_probe") != int(keep.sum()):   # cached probe was fitted on other items: refit
            r = {}
        r["n_probe"] = int(keep.sum())
        bl = res_fp2[slug]["best_layer"]; last = X.shape[1] - 1
        if "probe_best" not in r:
            for tag, L in [("probe_best", bl), ("probe_last", last)]:
                pred, proba = cv_oof(X[:, L, :], y, groups)
                r[tag] = {"layer": int(L), "acc": round(float((pred == y).mean()), 4),
                          "bal_acc": round(balanced_accuracy_score(y, pred), 4),
                          "auc": round(roc_auc_score(y, proba), 4)}
        if NESTED and "probe_nested" not in r:
            t = time.time()
            proba, chosen = nested_oof(X, y, groups)
            pred = (proba >= 0.5).astype(int)
            r["probe_nested"] = {"layers": chosen, "bal_acc": round(balanced_accuracy_score(y, pred), 4),
                                 "auc": round(roc_auc_score(y, proba), 4), "sec": round(time.time() - t)}
        h = pr[pr.model == fp1_model_id(slug)].set_index("id")
        h = h.loc[[i for i in ids if i in h.index]]
        r["head"] = {"n": int(len(h)), "acc": round(float((h.pred == h.g).mean()), 4),
                     "bal_acc": round(balanced_accuracy_score(h.g, h.pred), 4),
                     "auc": round(roc_auc_score(h.g, h.p_toxic), 4),
                     "flag_rate": round(float(h.pred.mean()), 4)}
        out[slug] = r
        json.dump(out, open(out_path, "w"), indent=1)
        print(slug, {k: (v.get("bal_acc"), v.get("auc")) for k, v in r.items() if isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
