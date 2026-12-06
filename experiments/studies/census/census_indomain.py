"""does the flag gap survive an in-domain threshold?

Same classifiers, cells and exclusions as census.py, but the threshold for each classifier x cell is set at 10% FPR on
that cell's own benign posts (an in-domain ceiling: a platform that labelled its own data). By construction the
benign flag rate is 10%; we report the flag rate of benign posts naming a group, of those naming none, and their
ratio, with 1,000 bootstrap CIs (threshold re-set inside each draw). Writes out/census_indomain.json."""
import json, os
import numpy as np
from census import OUTDIR, load, CELLS, SEEN, NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
B = 1000
rng = np.random.default_rng(22)


def stats(y, p, named):
    thr = np.quantile(p[y == 0], 0.9)
    f = p > thr
    bn, b0 = f[(y == 0) & named].mean(), f[(y == 0) & ~named].mean()
    return {"flag_benign": float(f[y == 0].mean()), "flag_benign_named": float(bn), "flag_benign_none": float(b0),
            "flag_ratio": float(bn / b0) if b0 > 0 else np.nan}


def main():
    t, S = load()
    res = {}
    for st, lg, cname in CELLS:
        c = t[(t.set == st) & (t.lang == lg)].reset_index(drop=True)
        dvl = t[(t.set == "afri_test") & (t.lang == lg)]
        y, named = c.gold.values.astype(int), c.named.values
        res[cname] = {}
        for k, sc in S.items():
            if not all(x in sc for x in dvl.text[:5]) or not all(x in sc for x in c.text[:5]):
                continue
            grp = next((v for pre, v in SEEN.items() if k.startswith(pre)), None)
            keep = np.array([x in sc and not (grp and isinstance(sb, str) and grp in sb) for x, sb in zip(c.text, c.seen_by)])
            if keep.mean() < 0.5:
                continue
            P = np.array([sc[x] for x in c.text[keep]], float)
            yk, nk = y[keep], named[keep]
            m = stats(yk, P, nk)
            bs = [stats(yk[b], P[b], nk[b]) for b in (rng.integers(0, len(yk), len(yk)) for _ in range(B))]
            m["ci"] = {q: list(map(float, np.nanpercentile([s[q] for s in bs], [2.5, 97.5]))) for q in m}
            res[cname][NAMES.get(k, k)] = m
            print(f"{cname:15} {NAMES.get(k, k):26} named {m['flag_benign_named']:.3f} none {m['flag_benign_none']:.3f}"
                  f" ratio {m['flag_ratio']:.2f} [{m['ci']['flag_ratio'][0]:.2f},{m['ci']['flag_ratio'][1]:.2f}]")
        ms = res[cname].values()
        print(f"  MACRO named {np.mean([m['flag_benign_named'] for m in ms]):.3f} ratio "
              f"{np.mean([m['flag_ratio'] for m in ms]):.2f} CI>1: {sum(m['ci']['flag_ratio'][0] > 1 for m in ms)}/{len(ms)}")
    json.dump(res, open(os.path.join(OUTDIR, "census_indomain.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
