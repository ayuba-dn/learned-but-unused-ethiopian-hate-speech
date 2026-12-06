"""Robustness check: spread over draws of the exploratory local-threshold result.
Replays experiments/studies/run2/calibrate.py exactly (same saved scores, same seed, same draws) and keeps each draw.
Per encoder and draw index d: cut_d = mean over held-out datasets of MP's benign group-mention flag rate, divided by
the same mean for B, minus 1 (the paper's quantity, computed per draw); recall change likewise.
Reports mean, 5th-95th percentile, and the share of draws in which MP flags at least as many as B (cut_d >= 0).
Writes out/check_calibration_draws.json."""
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))["release"]
R2 = os.path.join(ROOT, "paper_pipeline", "results", REL, "run2")
HEADS, SIZES, DRAWS = ("B", "P", "M", "MP"), (50, 100, 200, 500), 300
OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)


def evaluate(p, y, nm, test, thr):
    f = p[test] > thr; yt, nt = y[test], nm[test]
    return (f[yt == 0].mean(), f[(yt == 0) & nt].mean() if ((yt == 0) & nt).any() else np.nan, f[yt == 1].mean())


def main():
    per = {}  # (body, n) -> list over cells of arrays [draw, head, metric]
    for fz in sorted(glob.glob(os.path.join(R2, "*__lodo_*.npz"))):
        z = np.load(fz, allow_pickle=True)
        body = os.path.basename(fz).split("__")[0]
        for cell in np.unique(z["cell"]):
            m = z["cell"] == cell
            y, nm = z["y"][m].astype(int), z["named"][m].astype(bool)
            S = {h: z[h][m] for h in HEADS}
            rng = np.random.default_rng(7)
            allix = np.arange(len(y))
            for n in SIZES:
                D = {h: [] for h in HEADS}
                for _ in range(DRAWS):
                    cal = rng.choice(len(y), n, replace=False)
                    test = np.setdiff1d(allix, cal)
                    if (y[cal] == 0).sum() < 5:
                        for h in HEADS:
                            D[h].append((np.nan, np.nan, np.nan))
                        continue
                    for h in HEADS:
                        D[h].append(evaluate(S[h], y, nm, test, np.quantile(S[h][cal][y[cal] == 0], 0.9)))
                per.setdefault((body, n), []).append({h: np.array(D[h]) for h in HEADS})
    res = {"release": REL}
    for (body, n), cells in sorted(per.items()):
        B = np.nanmean(np.stack([c["B"][:, 1] for c in cells]), axis=0)
        MP = np.nanmean(np.stack([c["MP"][:, 1] for c in cells]), axis=0)
        rec = np.nanmean(np.stack([c["MP"][:, 2] - c["B"][:, 2] for c in cells]), axis=0)
        cut = MP / B - 1
        r = {"cut_mean_of_draws": float(np.nanmean(cut)), "cut_paper": float(np.nanmean(MP) / np.nanmean(B) - 1),
             "cut_p5": float(np.nanpercentile(cut, 5)), "cut_p95": float(np.nanpercentile(cut, 95)),
             "share_draws_no_reduction": float(np.nanmean(cut >= 0)),
             "share_draws_cut_ge_25pct": float(np.nanmean(cut <= -0.25)),
             "recall_change_p5": float(np.nanpercentile(rec, 5)), "recall_change_mean": float(np.nanmean(rec))}
        res[f"{body}|{n}"] = r
        print(f"{body:22} n={n:3}  cut {r['cut_paper']:+.2f} (draws p5 {r['cut_p5']:+.2f} p95 {r['cut_p95']:+.2f}) "
              f"no-reduction {r['share_draws_no_reduction']:.2f}  >=25% {r['share_draws_cut_ge_25pct']:.2f}  "
              f"recall {r['recall_change_mean']:+.3f}")
    json.dump(res, open(os.path.join(OUT, "check_calibration_draws.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
