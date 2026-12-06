"""Labeller sensitivity: the real-post head is trained on gpt-5.4-mini labels and
the election sample is scored with a GPT-5.4 + Gemini 3.1 Pro panel (contested excluded). Rescore the
ALL-fold election result with each labeller alone (no contested exclusion), so that Gemini-only labels
give a reference from a different model family. Same heads, seeds, thresholds and weighting as
real_repair.py (B = AfriHate only, T = AfriHate + real posts, lambda 0.2).
Usage: python panel_sensitivity.py <slug> -> enc/<slug>/panel_sensitivity.json
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts.parquet, enc/<slug>/; default error_scope/)."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import analyze_free as af
import es_paths
import real_repair as rr

GPT, GEM = "label_gpt_5_4.jsonl", "label_gemini_3_1_pro.jsonl"


def score(t, preds, scores, mode):
    s = af.sample_with({GPT: "label", GEM: "label"})
    s = s[(s.pool == "election") & s[GPT].notna() & s[GEM].notna()]
    s["panel"] = {"agreed": np.where(s[GPT] == s[GEM], s[GPT], "contested"),
                  "gemini": s[GEM].values, "gpt": s[GPT].values}[mode]
    pos = t.reset_index().set_index(["set", "row"])["index"]
    s["idx"] = [pos[(a, b)] for a, b in zip(s.set, s.row)]
    for h in preds:
        s[h] = preds[h][s.idx.values]; s[h + "_p"] = scores[h][s.idx.values]
    out = {}
    for lg, g in s.groupby("lang"):
        if lg != "amharic":
            continue
        g = g.reset_index(drop=True)
        g["w"] = af.reweight(g, af.stratum_sizes("election", lg))
        hate = lambda b: (b.panel == "hate").values
        nonhate = lambda b: ((b.panel != "contested") & (b.panel != "hate")).values
        r = {"panel_counts": g.panel.value_counts().to_dict()}
        for h in preds:
            r[h] = {"flag_nonhate": af.wboot(g, lambda b, h=h: af.wmean(b[h].values, b.w.values, nonhate(b))),
                    "recall_hate": af.wboot(g, lambda b, h=h: af.wmean(b[h].values, b.w.values, hate(b)))}
            ok = (g.panel != "contested").values
            r[h]["auc"] = round(float(roc_auc_score(hate(g)[ok], g[h + "_p"].values[ok], sample_weight=g.w.values[ok])), 3)
        r["T-B"] = {"flag_nonhate": af.wboot(g, lambda x: af.wmean(x["T"].values, x.w.values, nonhate(x)) - af.wmean(x["B"].values, x.w.values, nonhate(x))),
                    "recall_hate": af.wboot(g, lambda x: af.wmean(x["T"].values, x.w.values, hate(x)) - af.wmean(x["B"].values, x.w.values, hate(x)))}
        out[lg] = r
    return out


def main(slug, lam=0.2):
    enc = es_paths.out("enc", slug)
    t = pd.read_parquet(es_paths.out("texts.parquet")); t["k"] = t.text.str.strip()
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    tr = (t.set == "afri_train").values
    X = StandardScaler().fit(X[tr]).transform(X)
    Xa, ya = X[tr], t.gold.values[tr]
    tri = rr.triage_table(t, slug)
    tri = tri[~tri.k.isin(set(t.loc[t.set == "election", "k"]) | set(t.loc[t.set == "afri_test", "k"]))]
    pB = rr.fit_score(Xa, ya, X)
    pT = rr.fit_score(np.vstack([Xa, X[tri.idx.values]]), np.concatenate([ya, tri.y.values]), X,
                      rr.real_weights(len(ya), tri.y.values, lam))
    sc = {"B": pB, "T": pT}
    pr = {h: (sc[h] >= t.lang.map(rr.thresholds(t, sc[h])).values).astype(int) for h in sc}
    res = {m: score(t, pr, sc, m) for m in ("agreed", "gemini", "gpt")}
    json.dump(res, open(os.path.join(enc, "panel_sensitivity.json"), "w"), indent=1)
    print(slug, json.dumps(res), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
