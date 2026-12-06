"""Bootstrap intervals for the matched-recall diagnostic of Run 2.

Inputs: the held-out scores of the leave-one-family-out folds (<body>__lodo_*.npz) and, per held-out dataset, B's
recall at its AfriHate threshold (<body>.json). As in run2.py, each head's threshold is set so that its recall on
the dataset equals that recall. Statistics, MP vs B, macro over held-out datasets: relative change in the flag rate on
benign posts that name a group; change in AUC of benign group mentions vs toxic posts. Also Ms vs B AUC change.
1,000 bootstrap resamples of posts within dataset, thresholds re-set in each. Writes matched_ci.json."""
import glob, json, os
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "run2") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
B_REPS = 1000


def stats(y, nm, S, rec):
    out = {}
    bn = (y == 0) & nm
    for h in ("B", "MP", "Ms"):
        s = S[h]
        q = np.quantile(s[y == 1], 1 - rec) if rec > 0 else np.inf
        out[f"fn_{h}"] = float((s[bn] > q).mean()) if bn.any() else np.nan
        out[f"auc_{h}"] = float(roc_auc_score(np.r_[np.zeros(bn.sum()), np.ones((y == 1).sum())],
                                              np.r_[s[bn], s[y == 1]])) if bn.any() and (y == 1).any() else np.nan
    return out


def main():
    res = {}
    for fj in sorted(glob.glob(os.path.join(OUTDIR, "*.json"))):
        body = os.path.basename(fj)[:-5]
        if body in ("summary", "calibration", "matched_ci"):
            continue
        r = json.load(open(fj))
        recB = {c: v["point"]["B"]["recall"] for f, d in r["folds"].items() if f.startswith("lodo") for c, v in d.items()}
        full, draws = [], []
        rng = np.random.default_rng(31)
        per = []
        for fz in sorted(glob.glob(os.path.join(OUTDIR, f"{body}__lodo_*.npz"))):
            z = np.load(fz, allow_pickle=True)
            for c in np.unique(z["cell"]):
                m = z["cell"] == c
                per.append((z["y"][m].astype(int), z["named"][m].astype(bool), {h: z[h][m] for h in ("B", "MP", "Ms")}, recB[str(c)]))

        def macro(items):
            st = [stats(*it) for it in items]
            rel = np.nanmean([(s["fn_MP"] - s["fn_B"]) / s["fn_B"] for s in st if s["fn_B"] > 0])
            dauc = np.nanmean([s["auc_MP"] - s["auc_B"] for s in st])
            dms = np.nanmean([s["auc_Ms"] - s["auc_B"] for s in st])
            return rel, dauc, dms

        point = macro(per)
        for _ in range(B_REPS):
            bs = []
            for y, nm, S, rec in per:
                ix = rng.integers(0, len(y), len(y))
                bs.append((y[ix], nm[ix], {h: v[ix] for h, v in S.items()}, rec))
            draws.append(macro(bs))
        d = np.array(draws)
        res[body] = {k: [float(point[i]), *map(float, np.nanpercentile(d[:, i], [2.5, 97.5]))]
                     for i, k in enumerate(("rel_flag_named_MP", "d_auc_MP", "d_auc_Ms"))}
        print(body, {k: [round(x, 3) for x in v] for k, v in res[body].items()}, flush=True)
    json.dump(res, open(os.path.join(OUTDIR, "matched_ci.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
