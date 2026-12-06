"""Experiment 4 -- statistics (McNemar LWO vs LFO, bootstrap CIs) + outcome.
Paths (env, optional): RP_EXP_DIR (<root>/exp4 and <root>/exp2/feat), RP_DATA_DIR (via exp4_families)."""
import json
import os

import numpy as np

from exp2_analyze import bootstrap_ci, mcnemar

from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp4")


def analyze(slug):
    R = json.load(open(os.path.join(OUT, f"results_{slug}.json"), encoding="utf-8"))
    import exp4_families
    from exp2_features import FEAT_DIR
    meta = json.load(open(os.path.join(FEAT_DIR, slug, "coded_meta.json")))
    y = np.load(os.path.join(FEAT_DIR, slug, "coded_labels.npy"))
    pair_ids = np.array(meta["pair_ids"])
    fam_of_pair, *_ = exp4_families.build()
    fam = np.array([fam_of_pair[p]["family"] for p in pair_ids])

    lwo = np.array(R["LWO"]["pred"]); lfo = np.array(R["LFO"]["pred"])
    cov = lfo >= 0
    out = {"slug": slug}
    # overall LWO vs LFO on covered examples (paired)
    n10, n01, p = mcnemar(y[cov], lwo[cov], lfo[cov])
    out["lwo_vs_lfo_overall"] = {
        "lwo_acc": round(float((lwo[cov] == y[cov]).mean()), 4),
        "lwo_ci": bootstrap_ci(y[cov], lwo[cov]),
        "lfo_acc": round(float((lfo[cov] == y[cov]).mean()), 4),
        "lfo_ci": bootstrap_ci(y[cov], lfo[cov]),
        "mcnemar_p": p, "lwo_only_correct": n10, "lfo_only_correct": n01}
    # per family
    out["per_family"] = {}
    for f in R["LFO"]["families_heldout"]:
        m = fam == f
        n10, n01, pf = mcnemar(y[m], lwo[m], lfo[m])
        out["per_family"][f] = {"n": int(m.sum()),
                                "lwo_acc": round(float((lwo[m] == y[m]).mean()), 4),
                                "lfo_acc": round(float((lfo[m] == y[m]).mean()), 4),
                                "gap": round(float((lwo[m] == y[m]).mean() - (lfo[m] == y[m]).mean()), 4),
                                "mcnemar_p": pf}
    # outcome
    go = out["lwo_vs_lfo_overall"]
    gap = go["lwo_acc"] - go["lfo_acc"]
    unseen = go["lfo_acc"]
    if unseen >= 0.70 and gap <= 0.05:
        oc = "A: transferable concept (strong unseen-family perf, small gap)"
    elif unseen >= 0.65 and gap <= 0.12:
        oc = "A/D: mostly conceptual with a modest family-specific component"
    elif unseen < 0.60:
        oc = "C: collapses on unseen families -> largely lexical/family memorisation"
    else:
        oc = "D: generalisation varies substantially by family"
    out["outcome"] = oc
    out["overall_gap"] = round(gap, 4)
    json.dump(out, open(os.path.join(OUT, f"analysis_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    return out


def _print(a):
    g = a["lwo_vs_lfo_overall"]
    print(f"\n===== Experiment 4 stats: {a['slug']} =====")
    print(f"LWO acc={g['lwo_acc']:.3f} CI{g['lwo_ci']}  vs  LFO acc={g['lfo_acc']:.3f} CI{g['lfo_ci']}  "
          f"gap={a['overall_gap']:+.3f}  McNemar p={g['mcnemar_p']}")
    print(f"OUTCOME: {a['outcome']}")
    print(f"{'family':18}{'n':>4}{'LWO':>8}{'LFO':>8}{'gap':>8}{'p':>8}")
    for f, d in sorted(a["per_family"].items(), key=lambda kv: -kv[1]["gap"]):
        print(f"{f:18}{d['n']:>4}{d['lwo_acc']:>8.3f}{d['lfo_acc']:>8.3f}{d['gap']:>+8.3f}{d['mcnemar_p']:>8.4f}")


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        _print(analyze(slug))
