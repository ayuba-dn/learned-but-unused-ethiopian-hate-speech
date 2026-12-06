"""Missed implicit hate on ICB: do classifiers miss implicit hate more often than explicit hate?

ICB's hostile items are hate against an ethnic group, half explicit (`hate_explicit`) and half implicit
(`hate_implicit`: no explicitly hateful word; coded references, stereotypes, metaphor). For each model in
predictions.csv (icb_eval.py):
  miss rate on explicit / implicit hate at a matched operating point: per language, the threshold on
  p(toxic) that flags 10% of ICB benign items (the same threshold for both hate types, so the
  comparison does not depend on each model's default cut-off);
  AUC of explicit hate vs benign and implicit hate vs benign (threshold-free);
  bootstrap 95% CIs (items resampled within each group) for both differences.
The two hate types are different sentences (not paired), so the difference may also reflect other
properties of the generated items; the implicit items are pending native-speaker validation.

Paths (env, optional): ICB_PRED_DIR (predictions.csv; default out/), RP_OUT_DIR (writes
icb_implicit.json; default out/).
Usage: python icb_implicit.py
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = os.path.join(os.environ.get("ICB_PRED_DIR") or os.path.join(HERE, "out"), "predictions.csv")
OUT = os.environ.get("RP_OUT_DIR") or os.path.join(HERE, "out")
FPR, REPS = 0.10, 1000
rng = np.random.default_rng(0)


def auc(neg, pos):
    return float(roc_auc_score(np.r_[np.zeros(len(neg)), np.ones(len(pos))], np.r_[neg, pos]))


def ci(vals, est):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [round(float(est), 3), round(float(lo), 3), round(float(hi), 3)]


def one_model(g):
    ben = g[~g.context.str.startswith("hate")]
    ex, im = g[g.context == "hate_explicit"], g[g.context == "hate_implicit"]
    thr = ben.groupby("language").p_toxic.quantile(1 - FPR)
    miss = lambda d: float(1 - (d.p_toxic.values > d.language.map(thr).values).mean())
    d_miss, d_auc = [], []
    for _ in range(REPS):
        e, i, b = (x.iloc[rng.integers(0, len(x), len(x))] for x in (ex, im, ben))
        d_miss.append(miss(i) - miss(e))
        d_auc.append(auc(b.p_toxic, e.p_toxic) - auc(b.p_toxic, i.p_toxic))
    a_e, a_i = auc(ben.p_toxic, ex.p_toxic), auc(ben.p_toxic, im.p_toxic)
    r = dict(model=g.model_name.iloc[0], type=g.model_type.iloc[0], languages=sorted(g.language.unique()),
             n_benign=len(ben), n_explicit=len(ex), n_implicit=len(im),
             miss_explicit=round(miss(ex), 3), miss_implicit=round(miss(im), 3),
             miss_implicit_minus_explicit=ci(d_miss, miss(im) - miss(ex)),
             auc_explicit=round(a_e, 3), auc_implicit=round(a_i, 3),
             auc_explicit_minus_implicit=ci(d_auc, a_e - a_i))
    r["implicit_missed_more"] = r["miss_implicit_minus_explicit"][1] > 0
    return r


def main():
    p = pd.read_csv(PRED)
    rows = [one_model(g) for _, g in p.groupby("model_name")]
    for r in sorted(rows, key=lambda r: -r["miss_implicit_minus_explicit"][0]):
        print(f"{r['model']:32s} miss ex {r['miss_explicit']:.3f} im {r['miss_implicit']:.3f} "
              f"diff {r['miss_implicit_minus_explicit']}  AUC ex {r['auc_explicit']:.3f} im {r['auc_implicit']:.3f}")
    res = dict(fpr=FPR, reps=REPS, models=rows, n_models=len(rows),
               n_implicit_missed_more=sum(r["implicit_missed_more"] for r in rows),
               n_auc_lower_implicit=sum(r["auc_explicit_minus_implicit"][1] > 0 for r in rows))
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "icb_implicit.json"), "w"), indent=1)
    print(f"implicit missed more (CI > 0): {res['n_implicit_missed_more']} of {res['n_models']}; "
          f"lower AUC: {res['n_auc_lower_implicit']}")


if __name__ == "__main__":
    main()
