"""How many labelled posts from the new platform does the fix need?

Held-out datasets of the leave-one-family-out folds (scores saved by run2.py). For each head (B, P, M, MP) and each
calibration size n in {50, 100, 200, 500}: draw n posts at random from the held-out dataset (published labels), set
the threshold at the 90th percentile of the head's scores on the benign posts in the draw (the same 10%-FPR rule
as the AfriHate threshold), and evaluate on the remaining posts: benign flag rate, flag rate on benign posts naming a
group, toxic recall. 300 draws per n; mean and 2.5-97.5 percentiles over draws. 'full' = threshold set on the whole
dataset (in-domain ceiling). Also MP - B differences per draw (same draw for both heads).
Writes out/calibration.json and prints macro over held-out datasets."""
import glob, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: results/<release>/run2 when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "run2") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
HEADS, SIZES, DRAWS = ("B", "P", "M", "MP"), (50, 100, 200, 500), 300


def evaluate(p, y, nm, test, thr):
    f = p[test] > thr; yt, nt = y[test], nm[test]
    return (f[yt == 0].mean(), f[(yt == 0) & nt].mean() if ((yt == 0) & nt).any() else np.nan, f[yt == 1].mean())


def main():
    res = {}
    for fz in sorted(glob.glob(os.path.join(OUTDIR, "*__lodo_*.npz"))):
        z = np.load(fz, allow_pickle=True)
        body = os.path.basename(fz).split("__")[0]
        for cell in np.unique(z["cell"]):
            m = z["cell"] == cell
            y, nm = z["y"][m].astype(int), z["named"][m].astype(bool)
            S = {h: z[h][m] for h in HEADS}
            rng = np.random.default_rng(7)
            key = f"{body}|{cell}"; res[key] = {"n": int(m.sum())}
            allix = np.arange(len(y))
            res[key]["full"] = {h: dict(zip(("flag_benign", "flag_named", "recall"),
                                            map(float, evaluate(S[h], y, nm, allix, np.quantile(S[h][y == 0], 0.9)))))
                                for h in HEADS}
            for n in SIZES:
                D = {h: [] for h in HEADS}
                for _ in range(DRAWS):
                    cal = rng.choice(len(y), n, replace=False)
                    test = np.setdiff1d(allix, cal)
                    if (y[cal] == 0).sum() < 5:
                        continue
                    for h in HEADS:
                        D[h].append(evaluate(S[h], y, nm, test, np.quantile(S[h][cal][y[cal] == 0], 0.9)))
                out = {}
                for h in HEADS:
                    a = np.array(D[h])
                    out[h] = {k: [float(np.nanmean(a[:, i])), *map(float, np.nanpercentile(a[:, i], [2.5, 97.5]))]
                              for i, k in enumerate(("flag_benign", "flag_named", "recall"))}
                d = np.array(D["MP"]) - np.array(D["B"])
                out["MP-B"] = {k: [float(np.nanmean(d[:, i])), *map(float, np.nanpercentile(d[:, i], [2.5, 97.5]))]
                               for i, k in enumerate(("flag_benign", "flag_named", "recall"))}
                res[key][str(n)] = out
    json.dump(res, open(os.path.join(OUTDIR, "calibration.json"), "w"), indent=1)
    bodies = sorted({k.split("|")[0] for k in res})
    for b in bodies:
        ks = [k for k in res if k.startswith(b + "|")]
        print(f"--- {b} (macro over {len(ks)} held-out datasets)")
        for n in list(map(str, SIZES)) + ["full"]:
            row = []
            for h in HEADS:
                v = [res[k][n][h] for k in ks]
                g = (lambda q: np.nanmean([x[q][0] if n != "full" else x[q] for x in v]))
                row.append(f"{h}: named {g('flag_named'):.3f} recall {g('recall'):.3f}")
            dd = "" if n == "full" else " | MP-B named {:+.3f} (draw range {:+.3f}..{:+.3f}) recall {:+.3f}".format(
                np.mean([res[k][n]["MP-B"]["flag_named"][0] for k in ks]),
                np.mean([res[k][n]["MP-B"]["flag_named"][1] for k in ks]),
                np.mean([res[k][n]["MP-B"]["flag_named"][2] for k in ks]),
                np.mean([res[k][n]["MP-B"]["recall"][0] for k in ks]))
            print(f"  n={n:>4}  " + " ; ".join(row) + dd)


if __name__ == "__main__":
    main()
