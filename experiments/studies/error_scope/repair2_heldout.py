"""Held-out-group check for repair2.py.

Does the product-of-experts head (P, and GP) reduce over-flagging of groups it never saw named in its
training lexicon? Leave one group out, for each of the three groups named most in real posts (Oromo,
Amhara, Tigray): the held-out group's column is removed from the bias-only model's features and the
group-balancing cells no longer count it as a group. B does not use the lexicon and is unchanged.
Evaluation slices for held-out group H: I0/I1 = benign/toxic posts that name H and no other group;
N0/N1 = posts that name no group. Same metrics, matched recall and bootstrap as slice_eval.py; also
P_in (trained with the full lexicon, as in repair2.py) on the same slices, to show what is lost.
Usage: python repair2_heldout.py <slug>  -> enc/<slug>/repair2_heldout.json
"""
import json, os, sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import slice_eval as se
import real_repair as rr
import repair2 as r2
import es_paths

HELD = ("Oromo", "Amhara", "Tigray")


def main(slug):
    torch.set_num_threads(3)
    enc = es_paths.out("enc", slug)
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    t["k"] = t.text.str.strip()
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    tr = (t.set == "afri_train").values
    X = StandardScaler().fit(X[tr]).transform(X).astype(np.float32)
    te = (t.set == "afri_test").values
    ok = es_paths.eval_ok(t, slug) & ~se.disputed(t)
    L = r2.lexicon_features(t.text.values, t.lang.values)
    groups = sorted({g for d in se.identity_terms().values() for g in d})
    G = L[:, :len(groups)] > 0                     # which groups each post names
    any_g = G.any(1)
    Xa, ya, la = X[tr], t.gold.values[tr].astype(int), t.lang.values[tr]
    ones = np.ones(len(ya))

    def heads(Lf, gmask):
        b = LogisticRegression(C=1.0, max_iter=2000).fit(Lf[tr], ya).decision_function(Lf[tr])
        wG = r2.group_weights(la, gmask[tr], ya)
        return {"P": np.mean([r2.train_head(Xa, ya, ones, b, s, X) for s in r2.SEEDS], 0),
                "GP": np.mean([r2.train_head(Xa, ya, wG, b, s, X) for s in r2.SEEDS], 0)}

    zero = np.zeros(len(ya))
    S0 = {"B": np.mean([r2.train_head(Xa, ya, ones, zero, s, X) for s in r2.SEEDS], 0)}
    full = heads(L, any_g)
    S0["P_in"], S0["GP_in"] = full["P"], full["GP"]
    tB = rr.thresholds(t, S0["B"])
    out = {"slug": slug, "held": {}, "afri_test_auc": {}}
    rng = np.random.default_rng(14)
    pooled = {}
    for H in HELD:
        j = groups.index(H)
        Lf = L.copy()
        Lf[:, j] = 0
        gmask = (G[:, [k for k in range(len(groups)) if k != j]]).any(1)
        ho = heads(Lf, gmask)
        S = dict(S0, P_ho=ho["P"], GP_ho=ho["GP"])
        out["afri_test_auc"][H] = {h: round(se.auc(t.gold.values[te], p[te]), 3) for h, p in S.items()}
        only_H = G[:, j] & (G.sum(1) == 1)
        res_H = {}
        for name in list(se.PUBLIC) + [f"telegram-{lg}" for lg in r2.LANGS]:
            if name.startswith("telegram"):
                lg = name.split("-", 1)[1]
                m = (t.set == "telegram").values & (t.lang == lg).values
            else:
                st, lg = se.PUBLIC[name]
                m = (t.set == st).values & (t.lang == lg).values & ok
            m = m & (only_H | ~any_g)
            y, g = t.gold.values[m].astype(int), only_H[m]
            n = {"I0": int((g & (y == 0)).sum()), "I1": int((g & (y == 1)).sum()),
                 "N0": int((~g & (y == 0)).sum()), "N1": int((~g & (y == 1)).sum())}
            if n["I0"] < se.MIN_SLICE or n["N1"] + n["I1"] < se.MIN_SLICE:
                res_H[name] = {"counts": n, "skipped": True}
                continue
            point, draws, _ = se.evaluate(y, g, {h: p[m] for h, p in S.items()}, tB[lg], rng)
            res_H[name] = {"counts": n,
                           "flag_I0": {h: round(point[h]["flag_I0"], 3) for h in point},
                           "diff_vs_B": {h: {k: [round(float(point[h][k] - point["B"][k]), 3)] + se.ci(dr[k])
                                             for k in ("flag_I0", "flag_N0", "bpsn_auc", "auc")}
                                         for h, dr in draws.items()}}
            pooled[(H, name)] = draws
            print(f"[{slug}] held {H} {name} {n} flag_I0 {res_H[name]['flag_I0']}", flush=True)
        out["held"][H] = res_H
    macro = {}
    for h in ("P_in", "GP_in", "P_ho", "GP_ho"):
        md = {}
        for k in ("flag_I0", "flag_N0", "bpsn_auc", "auc"):
            pt = [out["held"][H][s]["diff_vs_B"][h][k][0] for (H, s) in pooled]
            boot = np.nanmean(np.stack([pooled[c][h][k].values for c in pooled]), axis=0)
            md[k] = [round(float(np.mean(pt)), 3)] + se.ci(boot)
        macro[h] = md
    out["macro_cells"] = [f"{H}|{s}" for (H, s) in pooled]
    out["macro_diff_vs_B"] = macro
    json.dump(out, open(os.path.join(enc, "repair2_heldout.json"), "w"), indent=1)
    print(f"[{slug}] macro over {len(pooled)} cells:", json.dumps(macro), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
