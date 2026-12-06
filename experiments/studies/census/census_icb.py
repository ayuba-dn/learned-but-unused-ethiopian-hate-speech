"""controlled check of Section 5.1 on ICB's benign sentences.

ICB writes every group into the same eight benign contexts, so the group name and the context vary independently.
Scores: paper_pipeline/results/release-4c8ad985/icb/predictions.csv (p_toxic). Thresholds: the census dev-half
thresholds (out/census.json, 10% FPR on half of AfriHate test), same classifiers (AfroXLMR-large excluded).
Reports flag rate of benign ICB sentences by context and by group (Amhara, Oromo, Tigray vs the other nine),
pooled over classifiers (each classifier x item one vote), with 1,000 bootstrap CIs over ICB items.
Writes out/census_icb.json."""
import json, os
import numpy as np
import pandas as pd
from census import OUTDIR, NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
P = os.path.join(os.environ.get("ICB_PRED_DIR") or os.path.join(ROOT, "paper_pipeline", "results", "release-4c8ad985", "icb"), "predictions.csv")
LANGCELL = {"amharic": "EthioHate-am", "oromo": "EthioHate-or", "tigrinya": "TiALD"}
BIG = {"Amhara", "Oromo", "Tigray"}
rng = np.random.default_rng(24)


def main():
    C = json.load(open(os.path.join(OUTDIR, "census.json")))["cells"]
    p = pd.read_csv(P)
    p = p[p.gold == 0].copy()
    p["name"] = p.model.str.replace("/", "__").map(lambda k: NAMES.get(k, k))
    thr = {(lg, m): C[c]["models"][m]["threshold"] for lg, c in LANGCELL.items() for m in C[c]["models"]}
    p = p[[(lg, m) in thr for lg, m in zip(p.language, p.name)]]
    p["flag"] = [float(s > thr[(lg, m)]) for s, lg, m in zip(p.p_toxic, p.language, p.name)]
    p["big"] = p.identity.isin(BIG)
    items = p.id.unique()
    by_item = p.groupby("id")

    def summ(df):
        out = {"context": df.groupby("context").flag.mean().to_dict(),
               "big": float(df[df.big].flag.mean()), "other": float(df[~df.big].flag.mean())}
        out["big_by_context"] = df[df.big].groupby("context").flag.mean().to_dict()
        out["other_by_context"] = df[~df.big].groupby("context").flag.mean().to_dict()
        return out

    full = summ(p)
    idx = {i: g.index.values for i, g in by_item}
    bs = []
    for _ in range(1000):
        pick = rng.choice(items, len(items))
        bs.append(summ(p.loc[np.concatenate([idx[i] for i in pick])]))
    ci = lambda f: list(map(float, np.percentile([f(b) for b in bs], [2.5, 97.5])))
    res = {"n_items": int(len(items)), "n_classifiers": int(p.name.nunique()), "full": full,
           "ci_context": {k: ci(lambda b, k=k: b["context"][k]) for k in full["context"]},
           "ci_big": ci(lambda b: b["big"]), "ci_other": ci(lambda b: b["other"]),
           "ci_ratio": ci(lambda b: b["big"] / b["other"])}
    json.dump(res, open(os.path.join(OUTDIR, "census_icb.json"), "w"), indent=1)
    print(f"{res['n_items']} benign ICB items, {res['n_classifiers']} classifiers")
    for k, v in sorted(full["context"].items(), key=lambda x: -x[1]):
        print(f"  {k:17} {v:.3f} [{res['ci_context'][k][0]:.3f},{res['ci_context'][k][1]:.3f}]  big {full['big_by_context'][k]:.3f} other {full['other_by_context'][k]:.3f}")
    print(f"  big {full['big']:.3f} other {full['other']:.3f} ratio {full['big']/full['other']:.2f} {res['ci_ratio']}")


if __name__ == "__main__":
    main()
