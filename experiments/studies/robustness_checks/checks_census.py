"""Robustness checks on the census. Read-only on the release results.

Check 2 (length): for each classifier x cell, the flag ratio after reweighting benign posts that name no group to
the length distribution (character-length deciles of the named posts) of benign posts that name a group; and a
logistic regression flag ~ named + log(length) per classifier x cell (odds ratio of `named`).
Check 4 (matcher): the flag ratio when posts matched ONLY through a region form (Oromia, Tigray as region, any root
followed by the word for 'region') are dropped from the analysis.
Same thresholds, cells and seen-data exclusions as experiments/studies/census/census.py. 1,000 bootstrap resamples.
Writes out/checks_census.json."""
import json, os, re, sys
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))["release"]
os.environ["CENSUS_OUT"] = os.path.join(ROOT, "paper_pipeline", "results", REL, "census")
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "census"))
import census as C  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "identity_skew"))
from common import TERMS, pattern  # noqa: E402

OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
B = 1000
rng = np.random.default_rng(21)
REGION_FORMS = {"ኦሮሚያ", "Oromiyaa"}            # Oromia (region); Tigray handled by context below
REGION_WORD = re.compile(r"(?:ክልል|Naannoo|Naannoon)")  # 'region' (Amharic/Tigrinya, Afaan Oromoo)


def person_only_named(text, lang):
    """Group named through a form that is not a region name and not followed by the word for region."""
    t = C.groups_named.__globals__["STRIP"][lang].sub(" ", text) if lang in C.groups_named.__globals__["STRIP"] else text
    for g, forms in TERMS[lang].items():
        fs = [f for f in forms if f not in REGION_FORMS and not (g == "Tigray" and f == "ትግራይ")]
        if fs and pattern(fs).search(t):
            for m in pattern(fs).finditer(t):
                if not REGION_WORD.match(t[m.end():m.end() + 12].lstrip()):
                    return True
    return False


def ratio(F, named, none_w=None):
    a = F[named].mean()
    b = np.average(F[~named], weights=none_w) if none_w is not None else F[~named].mean()
    return a / b if b > 0 else np.nan


def len_weights(L, named):
    q = np.quantile(L[named], np.linspace(0, 1, 11)[1:-1])
    bn, b0 = np.digitize(L[named], q), np.digitize(L[~named], q)
    pn = np.bincount(bn, minlength=10) / len(bn)
    p0 = np.bincount(b0, minlength=10) / len(b0)
    return np.where(p0[b0] > 0, pn[b0] / np.maximum(p0[b0], 1e-12), 0)


def log_or(F, nm, L):
    if F.min() == F.max():
        return np.nan
    X = np.column_stack([nm.astype(float), np.log1p(L)])
    return float(np.exp(LogisticRegression(penalty=None, max_iter=500).fit(X, F).coef_[0][0]))


def main():
    t, S = C.load()
    dv = C.dev_half(t)
    res = {"release": REL, "cells": {}}
    for st, lg, cname in C.CELLS:
        c = t[(t.set == st) & (t.lang == lg)].reset_index(drop=True)
        y, named = c.gold.values.astype(int), c.named.values
        L = c.text.str.len().values.astype(float)
        person = np.array([person_only_named(x, lg) if n else False for x, n in zip(c.text, named)])
        region_only = named & ~person
        cell = {"n_benign_named": int((named & (y == 0)).sum()),
                "n_benign_region_only": int((region_only & (y == 0)).sum()),
                "len_median_named": float(np.median(L[named & (y == 0)])),
                "len_median_none": float(np.median(L[~named & (y == 0)])), "models": {}}
        for k, sc in S.items():
            dvl = dv[dv.lang == lg]
            if not all(x in sc for x in dvl.text[:5]) or not all(x in sc for x in c.text[:5]):
                continue
            grp = next((v for pre, v in C.SEEN.items() if k.startswith(pre)), None)
            keep = np.array([x in sc and not (grp and isinstance(sb, str) and grp in sb) for x, sb in zip(c.text, c.seen_by)])
            if keep.mean() < 0.5:
                continue
            thr = float(np.quantile([sc[x] for x, g in zip(dvl.text, dvl.gold) if g == 0], 0.9))
            P = np.array([sc.get(x, np.nan) for x in c.text], float)
            ben = keep & (y == 0)
            F, nm, Lb, ro = (P[ben] > thr).astype(float), named[ben], L[ben], region_only[ben]
            w = len_weights(Lb, nm)
            orr = log_or(F, nm, Lb)
            keep_p = ~ro
            m = {"raw": ratio(F, nm), "len_reweighted": ratio(F, nm, w),
                 "logit_or_named": orr,
                 "no_region": ratio(F[keep_p], nm[keep_p])}
            bs = {q: [] for q in ("raw", "len_reweighted", "no_region", "logit_or_named")}
            for _ in range(B):
                b = rng.integers(0, len(F), len(F))
                Fb, nb = F[b], nm[b]
                if nb.all() or not nb.any():
                    continue
                bs["raw"].append(ratio(Fb, nb))
                bs["len_reweighted"].append(ratio(Fb, nb, len_weights(Lb[b], nb)))
                kp = ~ro[b]
                bs["no_region"].append(ratio(Fb[kp], nb[kp]))
                bs["logit_or_named"].append(log_or(Fb, nb, Lb[b]))
            m["ci"] = {q: [float(v) for v in np.nanpercentile(v_, [2.5, 97.5])] for q, v_ in bs.items()}
            cell["models"][C.NAMES.get(k, k)] = m
        ms = list(cell["models"].values())
        cell["macro"] = {q: float(np.nanmean([m[q] for m in ms])) for q in ("raw", "len_reweighted", "no_region", "logit_or_named")}
        cell["macro"]["n_models"] = len(ms)
        for q in ("raw", "len_reweighted", "no_region"):
            cell["macro"][f"n_ci_above_1_{q}"] = int(sum(m["ci"][q][0] > 1 for m in ms))
        cell["macro"]["n_or_ci_above_1"] = int(sum(m["ci"]["logit_or_named"][0] > 1 for m in ms))
        res["cells"][cname] = cell
        print(f"== {cname}: benign named {cell['n_benign_named']} (region-only {cell['n_benign_region_only']}), "
              f"median length named {cell['len_median_named']:.0f} vs none {cell['len_median_none']:.0f}")
        print("   macro", {q: round(v, 2) for q, v in cell["macro"].items()})
    tot = {q: sum(c["macro"][q] for c in res["cells"].values()) for q in
           ("n_models", "n_ci_above_1_raw", "n_ci_above_1_len_reweighted", "n_ci_above_1_no_region", "n_or_ci_above_1")}
    rr = lambda q: [round(min(c["macro"][q] for c in res["cells"].values()), 2), round(max(c["macro"][q] for c in res["cells"].values()), 2)]
    res["summary"] = {**tot, "range_raw": rr("raw"), "range_len": rr("len_reweighted"), "range_no_region": rr("no_region"),
                      "range_or": rr("logit_or_named")}
    print("SUMMARY", res["summary"])
    json.dump(res, open(os.path.join(OUT, "checks_census.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
