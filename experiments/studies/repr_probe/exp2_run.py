"""Experiment 2 orchestration: train every head (identical protocol) on frozen
features, evaluate on AfriHate test + coded benchmark, run the supervision
diagnostic, and save per-example predictions for stats/category analysis.
Paths (env, optional): RP_EXP_DIR -> features from and results to <root>/exp2 (default repr_probe/exp2).
"""
import json
import os

import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

import exp2_train as T
from exp2_features import FEAT_DIR
from exp2_heads import HEADS

from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp2")
POOLINGS = ["cls", "mean", "target_mean"]


def _metrics(y, pred, pos=1):
    return {
        "acc": round(accuracy_score(y, pred), 4),
        "macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 4),
        "macro_p": round(precision_score(y, pred, average="macro", zero_division=0), 4),
        "macro_r": round(recall_score(y, pred, average="macro", zero_division=0), 4),
        "toxic_f1": round(f1_score(y, pred, pos_label=pos, zero_division=0), 4),
        "toxic_p": round(precision_score(y, pred, pos_label=pos, zero_division=0), 4),
        "toxic_r": round(recall_score(y, pred, pos_label=pos, zero_division=0), 4),
    }


def run(slug, device="cpu"):
    print(f"\n######## Experiment 2: {slug} ########")
    res = {"slug": slug, "heads": {}, "diagnostic": {}, "ceiling": {}}

    # coded metadata
    _, _, cy, _, cmeta = T.load_feats(slug, "coded")
    res["coded_meta"] = cmeta
    res["coded_labels"] = cy.tolist()

    # ---- heads trained on AfriHate ----
    for hn in HEADS:
        head, vf1, eps = T.train_head(hn, slug, device)
        # AfriHate test
        atok, amask, ay, atgt, _ = T.load_feats(slug, "afri_test")
        ap = T._predict(head, atok, amask, atgt, device).argmax(1)
        # coded
        ctok, cmask, _, ctgt, _ = T.load_feats(slug, "coded")
        cprob = T._predict(head, ctok, cmask, ctgt, device)
        cp = cprob.argmax(1)
        fn = int(((cy == 1) & (cp == 0)).sum())
        fp = int(((cy == 0) & (cp == 1)).sum())
        res["heads"][hn] = {
            "pooling": HEADS[hn].pooling, "val_f1": round(vf1, 4), "epochs": eps,
            "afri": _metrics(ay, ap),
            "coded": {**_metrics(cy, cp), "fn_fig": fn, "fp_lit": fp,
                      "pred": cp.tolist(), "p_toxic": [round(float(x), 4) for x in cprob[:, 1]]},
        }
        print(f"  {hn:12} AfriHate mF1={res['heads'][hn]['afri']['macro_f1']:.3f} | "
              f"coded acc={res['heads'][hn]['coded']['acc']:.3f} "
              f"mF1={res['heads'][hn]['coded']['macro_f1']:.3f} FN={fn}")

    # ---- supervision diagnostic + recovery ceiling (trained ON coded) ----
    for pooling in POOLINGS:
        res["diagnostic"][pooling] = {}
        for clf in ["linear", "mlp"]:
            oof, y, _ = T.coded_cv_probe(slug, pooling, clf)
            fn = int(((y == 1) & (oof == 0)).sum())
            res["diagnostic"][pooling][clf] = {**_metrics(y, oof), "fn_fig": fn,
                                               "pred": oof.tolist()}
        # ceiling for a pooling = best of {linear, mlp} coded-trained acc
        res["ceiling"][pooling] = max(res["diagnostic"][pooling][c]["acc"] for c in ("linear", "mlp"))
        print(f"  [diagnostic] {pooling:12} linear acc={res['diagnostic'][pooling]['linear']['acc']:.3f} "
              f"mlp acc={res['diagnostic'][pooling]['mlp']['acc']:.3f}")

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"results_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    print("  wrote", os.path.join(OUT, f"results_{slug}.json"))
    return res


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base"]):
        run(slug)
