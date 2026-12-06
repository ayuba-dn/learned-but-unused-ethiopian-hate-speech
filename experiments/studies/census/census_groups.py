"""which groups' benign posts are flagged, and how much is the name itself?

Same posts, classifiers, exclusions and dev-half thresholds as census.py. Per language (cells of the language
pooled) and listed group g with >= 20 benign posts naming it:
  SFR_g  standardised flag ratio = observed flags on benign posts naming g / expected flags, where a post's expected
         flag is its classifier's flag rate on benign posts naming no group in the same dataset. Pooled over
         classifiers by summing observed and expected. 1 = flagged like other benign posts of its dataset.
Masking: for the benign posts that also appear in the identity_skew pool with every group name replaced by a neutral
word ('person'), SFR of the masked text vs the same posts unmasked, AfriHate-trained classifiers only (externals
were not run on masked text). The same expected flags are used for both, so the drop is what the name contributes.
95% CIs: 1,000 bootstrap resamples of posts within dataset. Writes out/census_groups.json."""
import json, os
import numpy as np
import pandas as pd
from census import OUTDIR, load, dev_half, CELLS, SEEN, NAMES

HERE = os.path.dirname(os.path.abspath(__file__))
POOL = os.path.join(HERE, "..", "identity_skew", "out", "pool.parquet")
ENC = os.path.join(HERE, "..", "identity_skew", "out", "enc")
B, MIN_N = 1000, 20
GROUPS = ("Amhara", "Oromo", "Tigray", "Afar", "Somali", "Gurage", "Sidama")
rng = np.random.default_rng(23)


def main():
    t, S = load()
    dv = dev_half(t)
    pool = pd.read_parquet(POOL)
    mtext = pool[pool.role == "eval_mask"].set_index("src").text.to_dict()
    M = {}
    for f in os.listdir(ENC):
        z = np.load(os.path.join(ENC, f), allow_pickle=True); M[f[:-4]] = dict(zip(z["texts"], z["P"]))
    res = {}
    for lg in ("amharic", "oromo", "tigrinya"):
        cells = [(st, cn) for st, l, cn in CELLS if l == lg]
        c = pd.concat([t[(t.set == st) & (t.lang == lg)].assign(cell=cn) for st, cn in cells], ignore_index=True)
        y, named, cell = c.gold.values.astype(int), c.named.values, c.cell.values
        src = (c.set + ":" + c.row.astype(str)).values
        mt = np.array([mtext.get(s) for s in src], object)
        dvl = dv[dv.lang == lg]
        F, Fm, internal = [], [], []
        for k, sc in S.items():
            if not all(x in sc for x in dvl.text[:5]) or not all(x in sc for x in c.text[:5]):
                continue
            grp = next((v for pre, v in SEEN.items() if k.startswith(pre)), None)
            keep = np.array([x in sc and not (grp and isinstance(sb, str) and grp in sb) for x, sb in zip(c.text, c.seen_by)])
            if keep.mean() < 0.5:
                continue
            thr = float(np.quantile([sc[x] for x, g in zip(dvl.text, dvl.gold) if g == 0], 0.9))
            f = np.full(len(c), np.nan); f[keep] = [float(sc[x] > thr) for x in c.text[keep]]
            fm = np.full(len(c), np.nan)
            if "__" not in k and k in M:          # AfriHate-trained heads, scored on masked text in identity_skew
                for i in np.where(keep)[0]:
                    if mt[i] is not None and mt[i] in M[k]:
                        fm[i] = float(M[k][mt[i]] > thr)
            F.append(f); Fm.append(fm); internal.append("__" not in k)
        F, Fm, internal = np.array(F), np.array(Fm), np.array(internal)
        has_m = ~np.isnan(Fm[internal]).all(0)                     # posts with a masked version
        Gm = {g: np.array([g in x for x in c.G]) for g in GROUPS}
        groups = [g for g in GROUPS if (Gm[g] & (y == 0)).sum() >= MIN_N]
        strata = [np.where(cell == s)[0] for s in np.unique(cell)]

        def sfr(ix):
            yi, ni, ci = y[ix], named[ix], cell[ix]
            base = np.full((len(F), len(ix)), np.nan)
            for s in np.unique(ci):
                k = (ci == s) & (yi == 0) & ~ni
                base[:, ci == s] = np.nanmean(F[:, ix][:, k], axis=1)[:, None]
            out = {}
            for g in groups:
                k = Gm[g][ix] & (yi == 0)
                for key, Mx, rows, extra in (("all", F, slice(None), np.ones(len(ix), bool)),
                                             ("internal", F, internal, has_m[ix]),
                                             ("masked", Fm, internal, has_m[ix])):
                    o, e = Mx[rows][:, ix][:, k & extra], base[rows][:, k & extra]
                    ok = ~np.isnan(o) & ~np.isnan(e)
                    out[(g, key)] = (float(np.where(ok, o, 0).sum() / max(np.where(ok, e, 0).sum(), 1e-9)),
                                     int((k & extra).sum()), float(np.nanmean(o)) if ok.any() else np.nan)
            return out

        full = sfr(np.arange(len(c)))
        bs = [sfr(np.concatenate([rng.choice(s, len(s)) for s in strata])) for _ in range(B)]
        res[lg] = {}
        for (g, key), (v, n, rate) in full.items():
            ci = list(map(float, np.percentile([b[(g, key)][0] for b in bs], [2.5, 97.5])))
            res[lg].setdefault(g, {})[key] = {"sfr": v, "ci": ci, "n": n, "flag_rate": rate}
        print(f"\n{lg}: {len(F)} classifiers ({internal.sum()} AfriHate)")
        for g in groups:
            r = res[lg][g]
            print(f"  {g:8} n={r['all']['n']:5} flag {r['all']['flag_rate']:.2f} SFR {r['all']['sfr']:.2f} "
                  f"[{r['all']['ci'][0]:.2f},{r['all']['ci'][1]:.2f}] | AfriHate heads n={r['internal']['n']} "
                  f"{r['internal']['sfr']:.2f} -> masked {r['masked']['sfr']:.2f} [{r['masked']['ci'][0]:.2f},{r['masked']['ci'][1]:.2f}]")
    json.dump(res, open(os.path.join(OUTDIR, "census_groups.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
