"""Follow-up to probe_controls.py: does the frozen encoder carry context beyond the
surface words? Same grouped folds (CMCS by word pair, ICB by identity group), 3 seeds.
(1) Hard subset: probe accuracy on items the surface (TF-IDF word+char) model gets wrong.
(2) Probe + words: stack OOF probabilities of surface model and probe (inner-fold stacking avoided by
    averaging probabilities; also a logistic stack fit within the outer training folds).
Probe layer: nested choice per outer fold (as probe_controls.nested). Writes out/selectivity_tests.json.
Paths (env, optional): RP_DATA_DIR (CMCS probe_dataset.json), RP_OUT_DIR (emb_*.npz in, json out),
ICB_FP2_DIR (ICB probe_dataset.json + emb). Defaults as in config.py / probe_controls.py."""
import json, os
import numpy as np
from probe1 import word_groups as P1W
from scipy.sparse import hstack
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from probe_controls import CMCS, OUT, FP2, SEEDS, folds, lr, DATA_DIR

ICB = {"AfroXLMR-Social": "AfroXLMR-Social", "Glot500": "Glot500", "AfroXLMR-base": "AfroXLMR-base",
       "AfriBERTa": "AfriBERTa", "XLM-R base": "XLM-R-base", "AfroXLMR-large": "AfroXLMR-large", "mBERT": "mBERT",
       "textdetox XLMR-large": "textdetox-xlmr-large", "mmBERT multiling.": "mmBERT-multiling",
       "textdetox Glot500": "textdetox-glot500", "uhhlt Amharic": "uhhlt-Amharic-HSD", "TiRoBERTa abuse": "TiRoBERTa-abuse"}


def surface_fit(tr_texts, y):
    vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True)
    X = hstack([vw.fit_transform(tr_texts), vc.fit_transform(tr_texts)]).tocsr()
    m = LogisticRegression(max_iter=3000, class_weight="balanced").fit(X, y)
    return lambda t: m.predict_proba(hstack([vw.transform(t), vc.transform(t)]).tocsr())[:, 1]


def pick_layer(X, y, g, seed):
    sc = []
    for L in range(X.shape[1]):
        p = np.zeros(len(y))
        for a, b in folds(y, g, seed + 1, k=4):
            p[b] = lr().fit(X[a, L], y[a]).predict_proba(X[b, L])[:, 1]
        sc.append(roc_auc_score(y, p))
    return int(np.argmax(sc))


def run_set(texts, X, y, g):
    PS, PP, PST = [], [], []
    for s in SEEDS:
        ps, pp, pst = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
        for tr, te in folds(y, g, s):
            L = pick_layer(X[tr], y[tr], g[tr], s)
            # inner OOF on train for the stacker
            ips, ipp = np.zeros(len(tr)), np.zeros(len(tr))
            for a, b in folds(y[tr], g[tr], s + 2, k=4):
                ips[b] = surface_fit(texts[tr][a], y[tr][a])(texts[tr][b])
                ipp[b] = lr().fit(X[tr][a, L], y[tr][a]).predict_proba(X[tr][b, L])[:, 1]
            st = LogisticRegression().fit(np.c_[ips, ipp], y[tr])
            ps[te] = surface_fit(texts[tr], y[tr])(texts[te])
            pp[te] = lr().fit(X[tr, L], y[tr]).predict_proba(X[te, L])[:, 1]
            pst[te] = st.predict_proba(np.c_[ps[te], pp[te]])[:, 1]
        PS.append(ps); PP.append(pp); PST.append(pst)
    ps, pp, pst = np.mean(PS, 0), np.mean(PP, 0), np.mean(PST, 0)
    S, P, ST = ps >= .5, pp >= .5, pst >= .5
    hard = S != y
    k = int((P[hard] == y[hard]).sum()); n = int(hard.sum())
    # chance on hard subset: balanced acc of probe there vs 0.5
    r = {"surface": {"bal_acc": round(balanced_accuracy_score(y, S), 4), "auc": round(roc_auc_score(y, ps), 4)},
         "probe": {"bal_acc": round(balanced_accuracy_score(y, P), 4), "auc": round(roc_auc_score(y, pp), 4)},
         "stack": {"bal_acc": round(balanced_accuracy_score(y, ST), 4), "auc": round(roc_auc_score(y, pst), 4)},
         "hard_n": n, "hard_probe_correct": k, "hard_probe_acc": round(k / max(n, 1), 4),
         "hard_binom_p_vs_0.5": float(binomtest(k, n, 0.5, alternative="greater").pvalue) if n else None,
         "easy_probe_acc": round(float((P[~hard] == y[~hard]).mean()), 4),
         "mcnemar_stack_vs_surface": None}
    a, b = (ST == y) & (S != y), (ST != y) & (S == y)
    r["mcnemar_stack_vs_surface"] = {"stack_only": int(a.sum()), "surface_only": int(b.sum()),
                                     "p": float(binomtest(int(min(a.sum(), b.sum())), int(a.sum() + b.sum()), .5).pvalue) if (a.sum() + b.sum()) else 1.0}
    return r


def main():
    out = {"cmcs": {}, "icb": {}}
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    t = np.array([e["sentence"] for e in ex])
    for name, slug in CMCS.items():
        d = np.load(os.path.join(OUT, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        out["cmcs"][name] = run_set(t, d["X"], d["labels"].astype(int), P1W(d["pair_ids"]))
        print("CMCS", name, out["cmcs"][name], flush=True)
        json.dump(out, open(os.path.join(OUT, "selectivity_tests.json"), "w"), indent=1)
    icb = json.load(open(os.path.join(FP2, "probe_dataset.json"), encoding="utf-8"))
    ti = np.array([e["text"] for e in icb])
    for name, slug in ICB.items():
        d = np.load(os.path.join(FP2, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        out["icb"][name] = run_set(ti, d["X"], d["labels"].astype(int), d["identity"])
        print("ICB", name, out["icb"][name], flush=True)
        json.dump(out, open(os.path.join(OUT, "selectivity_tests.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
