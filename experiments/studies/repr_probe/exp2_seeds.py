"""Experiment 2 over three seeds.

exp2_run.py trains every AfriHate head with seed 42 (exp2/results_<slug>.json). This script reruns the
same protocol with seeds 1 and 7 (exp2/seed_<s>/results_<slug>.json; the features in exp2/ are reused)
and summarises the three seeds without per-seed significance tests:
  per head: mean and sd of CMCS (coded) accuracy and AfriHate macro-F1;
  one McNemar test per comparison on SEED-AVERAGED predictions (mean p_toxic over seeds >= 0.5):
    architecture: best AfriHate-trained head (highest mean coded accuracy) vs the baseline head;
    supervision : the coded-trained head (seed-independent CV probe from exp2_run) vs that best head.
Paths: RP_EXP_DIR (as exp2_run). Output: exp2/seeds_summary_<slug>.json.
Usage: python exp2_seeds.py afro-xlmr-base AfroXLMR-Social
"""
import json
import os
import sys

import numpy as np

import exp2_run as R
import exp2_train as T
from exp2_analyze import mcnemar

SEEDS = [42, 1, 7]


def load(slug, seed):
    d = R.OUT if seed == 42 else os.path.join(R.OUT, f"seed_{seed}")
    return json.load(open(os.path.join(d, f"results_{slug}.json")))


def main(slugs):
    base_out = R.OUT
    for slug in slugs:
        for s in SEEDS[1:]:
            f = os.path.join(base_out, f"seed_{s}", f"results_{slug}.json")
            if os.path.exists(f):
                print(f"[{slug}] seed {s} exists, reused", flush=True)
                continue
            T.SEED = s
            R.OUT = os.path.join(base_out, f"seed_{s}")
            R.run(slug)
        R.OUT, T.SEED = base_out, 42
        runs = [load(slug, s) for s in SEEDS]
        y = np.array(runs[0]["coded_labels"])
        heads = list(runs[0]["heads"])
        summ = {"slug": slug, "seeds": SEEDS, "heads": {}}
        avgp = {}
        for h in heads:
            acc = [r["heads"][h]["coded"]["acc"] for r in runs]
            f1 = [r["heads"][h]["afri"]["macro_f1"] for r in runs]
            avgp[h] = np.mean([r["heads"][h]["coded"]["p_toxic"] for r in runs], axis=0)
            summ["heads"][h] = {"coded_acc_mean": round(float(np.mean(acc)), 4), "coded_acc_sd": round(float(np.std(acc, ddof=1)), 4),
                                "afri_f1_mean": round(float(np.mean(f1)), 4), "afri_f1_sd": round(float(np.std(f1, ddof=1)), 4),
                                "coded_acc_per_seed": acc, "coded_acc_seedavg_pred": round(float(((avgp[h] >= 0.5) == y).mean()), 4)}
        best = max((h for h in heads if h != "baseline"), key=lambda h: summ["heads"][h]["coded_acc_mean"])
        pb, pbase = (avgp[best] >= 0.5).astype(int), (avgp["baseline"] >= 0.5).astype(int)
        n10, n01, p = mcnemar(y, pb, pbase)
        summ["architecture_test"] = {"best_head": best, "best_only_correct": n10, "baseline_only_correct": n01, "mcnemar_p": p}
        ceil_pool = max(runs[0]["ceiling"], key=runs[0]["ceiling"].get)
        clf = max(runs[0]["diagnostic"][ceil_pool], key=lambda c: runs[0]["diagnostic"][ceil_pool][c]["acc"])
        coded = np.array(runs[0]["diagnostic"][ceil_pool][clf]["pred"])
        n10, n01, p = mcnemar(y, coded, pb)
        summ["supervision_test"] = {"coded_trained": f"{ceil_pool}:{clf}", "coded_acc": runs[0]["ceiling"][ceil_pool],
                                    "coded_only_correct": n10, "best_afri_only_correct": n01, "mcnemar_p": p}
        json.dump(summ, open(os.path.join(base_out, f"seeds_summary_{slug}.json"), "w"), indent=1)
        print(f"[{slug}]", json.dumps({k: v for k, v in summ.items() if k != "heads"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["afro-xlmr-base"])
