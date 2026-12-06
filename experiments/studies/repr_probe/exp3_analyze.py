"""Experiment 3 -- multi-seed aggregation, statistics, and A/B/C/D outcome.

Aggregates each regime over seeds (mean +/- std). The baseline-vs-multitask
comparison uses a POOLED McNemar test over all seeds' held-out predictions.

Outcome logic (encoder frozen AFTER training for the probe):
  probe up + HSD up   -> B (representation reshaped)
  probe flat + HSD up -> A (head learned to exploit an unchanged representation)
  both flat           -> C (auxiliary supervision insufficient)
  mixed / category     -> D
Paths (env, optional): RP_EXP_DIR (<root>/exp3 results in, analysis out), RP_DATA_DIR (via exp2_categorize).
"""
import json
import os

import numpy as np

import exp2_categorize
from exp2_analyze import mcnemar

from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp3")


def _res(slug):
    return json.load(open(os.path.join(OUT, f"results_{slug}.json"), encoding="utf-8"))


def _ms(xs):
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return (round(float(np.mean(xs)), 4), round(float(np.std(xs)), 4)) if xs else (None, None)


def classify_outcome(dprobe, dhsd, pt=0.03, ht=0.03):
    up_p, up_h = dprobe >= pt, dhsd >= ht
    if up_h and not up_p:
        return "A", "representation unchanged; auxiliary supervision taught the model to exploit it"
    if up_h and up_p:
        return "B", "auxiliary supervision reshaped the representation (probe also improved)"
    if not up_h and not up_p:
        return "C", "auxiliary contextual supervision changed neither probe nor downstream"
    return "D", "mixed (probe moved without downstream gain, or category-specific)"


def analyze(slug):
    R = _res(slug)
    y = np.array(R["coded_test_labels"])
    te_ids = R["coded_test_ids"]
    te_lname = R["coded_test_label_names"]
    _, by_id = exp2_categorize.build_categories()
    reg = R["regimes"]

    def agg(name, key, sub=None):
        vals = []
        for s in reg[name]["per_seed"]:
            v = s.get(key) if sub is None else s.get(key, {}).get(sub)
            vals.append(v)
        return _ms(vals)

    out = {"slug": slug, "seeds": R["seeds"], "n_test_sent": R["n_test_sent"],
           "n_test_words": R["n_test_words"], "pretrained": R["pretrained"], "regimes": {}}

    base_tm = agg("baseline", "probe_tm")[0]
    base_cls = agg("baseline", "probe_cls")[0]
    base_hsd = agg("baseline", "coded", "acc")[0]
    base_preds = np.concatenate([np.array(s["coded"]["pred"]) for s in reg["baseline"]["per_seed"]])
    y_pooled = np.tile(y, len(R["seeds"]))

    for name, r in reg.items():
        row = {"regime": r["regime"], "lambda": r["lambda"]}
        row["probe_tm_mean"], row["probe_tm_std"] = agg(name, "probe_tm")
        row["probe_cls_mean"], row["probe_cls_std"] = agg(name, "probe_cls")
        row["ctx_head_acc_mean"] = agg(name, "ctx_head_test_acc")[0]
        if r["regime"] != "context_only":
            row["afri_mf1_mean"], row["afri_mf1_std"] = agg(name, "afri_mf1")
            row["hsd_acc_mean"], row["hsd_acc_std"] = agg(name, "coded", "acc")
            row["hsd_mf1_mean"] = agg(name, "coded", "macro_f1")[0]
            row["fnr_mean"] = agg(name, "coded", "fnr")[0]
            row["d_hsd_vs_baseline"] = round(row["hsd_acc_mean"] - base_hsd, 4)
            row["d_probe_tm_vs_baseline"] = round(row["probe_tm_mean"] - base_tm, 4)
            row["d_probe_cls_vs_baseline"] = round(row["probe_cls_mean"] - base_cls, 4)
            preds = np.concatenate([np.array(s["coded"]["pred"]) for s in r["per_seed"]])
            _, _, p = mcnemar(y_pooled, preds, base_preds)
            row["mcnemar_vs_baseline_p_pooled"] = p
            if r["regime"] == "multitask":
                oc, desc = classify_outcome(row["d_probe_tm_vs_baseline"], row["d_hsd_vs_baseline"])
                oc_cls, _ = classify_outcome(row["d_probe_cls_vs_baseline"], row["d_hsd_vs_baseline"])
                row["outcome"], row["outcome_cls_pool"], row["outcome_desc"] = oc, oc_cls, desc
        out["regimes"][name] = row

    mts = {k: v for k, v in out["regimes"].items() if v["regime"] == "multitask"}
    best = max(mts, key=lambda k: mts[k]["hsd_acc_mean"])
    out["best_multitask"] = best

    # per-category recall, averaged across seeds: baseline vs best multitask
    def cat_recall(name):
        acc = {}
        for s in reg[name]["per_seed"]:
            for cat, d in s.get("per_category", {}).items():
                acc.setdefault(cat, {"n": d["n"], "recalls": []})["recalls"].append(d["recall"])
        return {cat: {"n": d["n"], "recall": round(float(np.mean(d["recalls"])), 3)} for cat, d in acc.items()}

    bc, mc = cat_recall("baseline"), cat_recall(best)
    out["per_category"] = {cat: {"n": bc[cat]["n"], "baseline_recall": bc[cat]["recall"],
                                 "multitask_recall": mc.get(cat, {}).get("recall")} for cat in bc}

    json.dump(out, open(os.path.join(OUT, f"analysis_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    return out


def _print(a):
    print(f"\n================= Experiment 3: {a['slug']}  (seeds {a['seeds']}) =================")
    print(f"held-out coded test: {a['n_test_words']} words / {a['n_test_sent']} sentences")
    print(f"pretrained probe(target-mean) = {a['pretrained']['probe_tm']:.3f}\n")
    print(f"{'regime':15}{'probeTM':>13}{'probeCLS':>13}{'HSD acc':>13}{'FNR':>6}{'AfriHate':>11}{'dHSD':>7}{'pooled p':>9}")
    for name, r in a["regimes"].items():
        def f(m, s): return f"{m:.3f}±{s:.02f}" if m is not None else "   -"
        print(f"{name:15}{f(r.get('probe_tm_mean'), r.get('probe_tm_std', 0)):>13}"
              f"{f(r.get('probe_cls_mean'), r.get('probe_cls_std', 0)):>13}"
              f"{f(r.get('hsd_acc_mean'), r.get('hsd_acc_std', 0)) if 'hsd_acc_mean' in r else '   -':>13}"
              f"{r.get('fnr_mean', float('nan')):>6.2f}"
              f"{f(r.get('afri_mf1_mean'), r.get('afri_mf1_std', 0)) if 'afri_mf1_mean' in r else '   -':>11}"
              f"{r.get('d_hsd_vs_baseline', 0):>+7.3f}{r.get('mcnemar_vs_baseline_p_pooled', float('nan')):>9.4f}")
    bm = a["regimes"][a["best_multitask"]]
    print(f"\nBest multitask: {a['best_multitask']}  ->  OUTCOME {bm.get('outcome')} "
          f"(CLS-pool view: {bm.get('outcome_cls_pool')})")
    print(f"  {bm.get('outcome_desc')}")
    print(f"  mean Δ probe(target-mean)={bm.get('d_probe_tm_vs_baseline'):+.3f}  "
          f"Δ probe(CLS)={bm.get('d_probe_cls_vs_baseline'):+.3f}  Δ HSD={bm.get('d_hsd_vs_baseline'):+.3f}")
    print(f"  context-head accuracy on unseen words = {bm.get('ctx_head_acc_mean')}")
    print(f"\n  per-category figurative recall (baseline -> best multitask):")
    for cat, c in sorted(a["per_category"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"    {cat:22} n={c['n']:>2}  {c['baseline_recall']:.2f} -> {c['multitask_recall']}")


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base"]):
        _print(analyze(slug))
