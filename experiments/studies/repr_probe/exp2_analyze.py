"""Experiment 2 -- statistics, utilization gap, and per-category analysis.
Paths (env, optional): RP_EXP_DIR (<root>/exp2 results in, analysis out), RP_DATA_DIR (via exp2_categorize)."""
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

import exp2_categorize
from exp2_heads import HEADS

from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp2")
HEAD_POOL = {h: HEADS[h].pooling for h in HEADS}
# which coded-trained ceiling pooling to compare each head against
CEIL_POOL = {"cls": "cls", "mean": "mean", "attn": "mean", "attn_tgt": "target_mean"}


def _res(slug):
    return json.load(open(os.path.join(OUT, f"results_{slug}.json"), encoding="utf-8"))


def bootstrap_ci(y, pred, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), np.asarray(pred)
    accs = []
    N = len(y)
    for _ in range(n):
        idx = rng.integers(0, N, N)
        accs.append((y[idx] == pred[idx]).mean())
    return round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)


def mcnemar(y, a, b):
    a, b, y = np.asarray(a), np.asarray(b), np.asarray(y)
    A, B = (a == y).astype(int), (b == y).astype(int)
    n10 = int(((A == 1) & (B == 0)).sum())
    n01 = int(((A == 0) & (B == 1)).sum())
    p = binomtest(min(n10, n01), n10 + n01, 0.5).pvalue if (n10 + n01) else 1.0
    return n10, n01, round(float(p), 5)


def analyze(slug):
    R = _res(slug)
    y = np.array(R["coded_labels"])
    meta = R["coded_meta"]
    _, by_id = exp2_categorize.build_categories()

    out = {"slug": slug, "heads": {}, "ceiling": R["ceiling"], "diagnostic": {}}

    # per-head coded stats + utilization
    best_afri_head, best_afri_acc = None, -1
    for hn, h in R["heads"].items():
        cp = np.array(h["coded"]["pred"])
        lo, hi = bootstrap_ci(y, cp)
        ceil_pool = CEIL_POOL.get(h["pooling"], "cls")
        ceil = R["ceiling"][ceil_pool]
        acc = h["coded"]["acc"]
        util = round((acc - 0.5) / (ceil - 0.5), 3) if ceil > 0.5 else None
        out["heads"][hn] = {
            "pooling": h["pooling"], "afri_macro_f1": h["afri"]["macro_f1"],
            "coded_acc": acc, "coded_ci": [lo, hi], "coded_macro_f1": h["coded"]["macro_f1"],
            "fn_fig": h["coded"]["fn_fig"], "fp_lit": h["coded"]["fp_lit"],
            "ceiling_pool": ceil_pool, "ceiling_acc": ceil,
            "gap": round(ceil - acc, 3), "utilization": util,
        }
        if acc > best_afri_acc:
            best_afri_head, best_afri_acc = hn, acc

    # diagnostic (coded-trained) stats
    for pool, d in R["diagnostic"].items():
        out["diagnostic"][pool] = {}
        for clf, m in d.items():
            cp = np.array(m["pred"])
            lo, hi = bootstrap_ci(y, cp)
            out["diagnostic"][pool][clf] = {"acc": m["acc"], "ci": [lo, hi],
                                            "macro_f1": m["macro_f1"], "fn_fig": m["fn_fig"]}

    # SUPERVISION test: best AfriHate-trained head vs the matched coded-trained ceiling head
    bh = R["heads"][best_afri_head]
    ceil_pool = CEIL_POOL.get(bh["pooling"], "cls")
    best_clf = max(R["diagnostic"][ceil_pool], key=lambda c: R["diagnostic"][ceil_pool][c]["acc"])
    coded_pred = np.array(R["diagnostic"][ceil_pool][best_clf]["pred"])
    n10, n01, p = mcnemar(y, coded_pred, np.array(bh["coded"]["pred"]))
    out["supervision_test"] = {
        "best_afri_head": best_afri_head, "afri_acc": best_afri_acc,
        "coded_trained": f"{ceil_pool}:{best_clf}", "coded_acc": R["ceiling"][ceil_pool],
        "coded_only_correct": n10, "afri_only_correct": n01, "mcnemar_p": p,
    }

    # ARCHITECTURE test: best head vs baseline (both AfriHate-trained)
    n10, n01, p = mcnemar(y, np.array(bh["coded"]["pred"]),
                          np.array(R["heads"]["baseline"]["coded"]["pred"]))
    out["architecture_test"] = {"best_head": best_afri_head, "baseline_acc": R["heads"]["baseline"]["coded"]["acc"],
                                "best_acc": best_afri_acc, "mcnemar_p": p}

    # per-category coded accuracy (figurative members only = the coded-hate cases)
    fig_idx = [i for i in range(len(y)) if meta["label_names"][i] == "figurative"]
    cats = defaultdict(list)
    for i in fig_idx:
        cats[by_id[meta["ids"][i]]["primary"]].append(i)
    out["categories"] = {}
    # compare: baseline (AfriHate) vs best coded-trained, per category (recall on figurative)
    coded_best_pred = coded_pred
    base_pred = np.array(R["heads"]["baseline"]["coded"]["pred"])
    for cat, idxs in cats.items():
        idxs = np.array(idxs)
        out["categories"][cat] = {
            "n": len(idxs),
            "baseline_recall": round(float((base_pred[idxs] == 1).mean()), 3),
            "best_afri_recall": round(float((np.array(bh["coded"]["pred"])[idxs] == 1).mean()), 3),
            "coded_trained_recall": round(float((coded_best_pred[idxs] == 1).mean()), 3),
        }

    json.dump(out, open(os.path.join(OUT, f"analysis_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    return out


def _print(a):
    print(f"\n==================== {a['slug']} ====================")
    print(f"{'head':13}{'pool':9}{'coded acc':>11}{'95% CI':>15}{'FN':>5}{'ceil':>7}{'gap':>7}{'util%':>7}")
    for hn, h in a["heads"].items():
        ci = h["coded_ci"]
        print(f"{hn:13}{h['pooling']:9}{h['coded_acc']:>11.3f}  [{ci[0]:.2f},{ci[1]:.2f}]{h['fn_fig']:>5}"
              f"{h['ceiling_acc']:>7.3f}{h['gap']:>7.3f}{(h['utilization'] or 0)*100:>7.0f}")
    s = a["supervision_test"]
    print(f"\n  SUPERVISION: best AfriHate head '{s['best_afri_head']}' acc={s['afri_acc']:.3f}  vs  "
          f"coded-trained '{s['coded_trained']}' acc={s['coded_acc']:.3f}  -> McNemar p={s['mcnemar_p']}")
    ar = a["architecture_test"]
    print(f"  ARCHITECTURE: baseline acc={ar['baseline_acc']:.3f} vs best head '{ar['best_head']}' "
          f"acc={ar['best_acc']:.3f}  -> McNemar p={ar['mcnemar_p']}")
    print(f"\n  per-category recall on figurative (coded hate):")
    print(f"  {'category':22}{'n':>4}{'baseline':>10}{'bestAfri':>10}{'codedTrn':>10}")
    for cat, c in sorted(a["categories"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {cat:22}{c['n']:>4}{c['baseline_recall']:>10.2f}{c['best_afri_recall']:>10.2f}{c['coded_trained_recall']:>10.2f}")


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        _print(analyze(slug))
