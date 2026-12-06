"""head retraining aimed at over-flagging of group mentions.

Same frozen deployed body and standardised mean-pooled features as slice_eval.py. Every head here is
the same torch MLP (768 -> 256 -> 1, ReLU, Adam 1e-3, weight decay 1e-4, batch 256, early stopping on
a 10% split of AfriHate train), trained on AfriHate train only, 3 seeds, seed-mean probability:
  B   plain cross-entropy (reference for this script)
  G   group-balanced: each (language, names a group, label) cell gets equal total weight, so benign
      posts that name a group weigh as much as any other cell (reweighting form of last-layer
      retraining on balanced groups; Kirichenko et al. 2022, Sagawa et al. 2019)
  P   product of experts with a bias-only model (Clark et al. 2019): a logistic regression on lexicon
      features only (which of the 12 groups is named, number of seed slur/coded terms, language) is
      fitted on AfriHate train; the head is trained on main logit + bias logit, and only the main
      logit is used at test time
  GP  both
Evaluation: as slice_eval.py (same sets, labels, slices, matched recall, bootstrap), differences
against this script's B. Group names in training and in the evaluation slices use the same lexicon.
Usage: python repair2.py <slug>   (SLICE_ALL_LABELS=1 for all published labels)
       -> enc/<slug>/repair2[_all].json
"""
import json, os, re, sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import slice_eval as se
import real_repair as rr
import es_paths

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "figurative_smoke"))
from seed_lexicon import SEED_LEXICON  # noqa: E402

SEEDS = (0, 1, 2)
LANGS = ("amharic", "oromo", "tigrinya")


def lexicon_features(texts, langs):
    """One column per named group, number of seed slur/coded terms, language one-hot."""
    terms = se.identity_terms()
    groups = sorted({g for d in terms.values() for g in d})
    F = np.zeros((len(texts), len(groups) + 1 + len(LANGS)), np.float32)
    for i, (x, lg) in enumerate(zip(texts, langs)):
        low = x.lower()
        for j, gname in enumerate(groups):
            for f in terms.get(lg, {}).get(gname, []):
                if (re.search(r"\b" + re.escape(f.lower()), low) if f[0].isascii() else f in x):
                    F[i, j] = 1
                    break
        F[i, len(groups)] = sum(1 for s in SEED_LEXICON.get(lg, []) if s.lower() in low)
        if lg in LANGS:
            F[i, len(groups) + 1 + LANGS.index(lg)] = 1
    return F


def train_head(X, y, w, bias_logit, seed, Xeval):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    perm = rng.permutation(n)
    va, tr = perm[: n // 10], perm[n // 10:]
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    wt, bt = torch.tensor(w, dtype=torch.float32), torch.tensor(bias_logit, dtype=torch.float32)
    lossf = torch.nn.BCEWithLogitsLoss(reduction="none")

    def loss_on(ix):
        z = net(Xt[ix]).squeeze(-1) + bt[ix]
        return (lossf(z, yt[ix]) * wt[ix]).sum() / wt[ix].sum()

    best, best_state, bad = np.inf, None, 0
    for ep in range(100):
        net.train()
        order = tr[rng.permutation(len(tr))]
        for s in range(0, len(order), 256):
            ix = torch.tensor(order[s:s + 256])
            opt.zero_grad()
            loss_on(ix).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(loss_on(torch.tensor(va)))
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 5:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xeval)).squeeze(-1)).numpy()


def group_weights(lang, g, y):
    w = np.zeros(len(y))
    cells = pd.Series(list(zip(lang, g, y)))
    counts = cells.value_counts()
    for c, k in counts.items():
        w[(cells == c).values] = 1.0 / k
    return w * len(y) / w.sum()


def main(slug):
    torch.set_num_threads(4)
    enc = es_paths.out("enc", slug)
    t = pd.read_parquet(es_paths.out("texts.parquet"))
    t["k"] = t.text.str.strip()
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    tr = (t.set == "afri_train").values
    X = StandardScaler().fit(X[tr]).transform(X).astype(np.float32)
    te = (t.set == "afri_test").values
    g_all = se.names_group(t.text.values, t.lang.values, se.identity_terms())
    keep_all = os.environ.get("SLICE_ALL_LABELS") == "1"
    ok = es_paths.eval_ok(t, slug) & (True if keep_all else ~se.disputed(t))

    Xa, ya, la, ga = X[tr], t.gold.values[tr].astype(int), t.lang.values[tr], g_all[tr]
    L = lexicon_features(t.text.values, t.lang.values)
    bias = LogisticRegression(C=1.0, max_iter=2000).fit(L[tr], ya)
    b_tr = bias.decision_function(L[tr])
    zero = np.zeros(len(ya))
    ones = np.ones(len(ya))
    wG = group_weights(la, ga, ya)
    spec = {"B": (ones, zero), "G": (wG, zero), "P": (ones, b_tr), "GP": (wG, b_tr)}
    S = {}
    for h, (w, b) in spec.items():
        S[h] = np.mean([train_head(Xa, ya, w, b, s, X) for s in SEEDS], axis=0)
        print(f"[{slug}] head {h} trained, AfriHate-test AUC {se.auc(t.gold.values[te], S[h][te]):.3f}", flush=True)
    tB = rr.thresholds(t, S["B"])

    rng = np.random.default_rng(14)
    out = {"slug": slug, "all_published_labels": keep_all, "sets": {},
           "afri_test_auc": {h: round(se.auc(t.gold.values[te], p[te]), 3) for h, p in S.items()},
           "bias_model_afri_test_auc": round(se.auc(t.gold.values[te], bias.decision_function(L[te])), 3)}
    rows = {}
    names = list(se.PUBLIC) + [f"telegram-{lg}" for lg in LANGS]
    for name in names:
        if name.startswith("telegram"):
            lg = name.split("-", 1)[1]
            m = (t.set == "telegram").values & (t.lang == lg).values
        else:
            st, lg = se.PUBLIC[name]
            m = (t.set == st).values & (t.lang == lg).values & ok
        y, g = t.gold.values[m].astype(int), g_all[m]
        n = {"n": int(m.sum()), "I0": int((g & (y == 0)).sum()), "I1": int((g & (y == 1)).sum()),
             "N0": int((~g & (y == 0)).sum()), "N1": int((~g & (y == 1)).sum())}
        point, draws, recB = se.evaluate(y, g, {h: p[m] for h, p in S.items()}, tB[lg], rng)
        res = {"counts": n, "recall_B": round(recB, 3),
               "point": {h: {k: (round(v, 3) if v == v else None) for k, v in d.items()} for h, d in point.items()},
               "diff_vs_B": {h: {k: [round(float(point[h][k] - point["B"][k]), 3) if point[h][k] == point[h][k] else None]
                                 + se.ci(dr[k]) for k in dr.columns} for h, dr in draws.items()}}
        out["sets"][name] = res
        if n["I0"] >= se.MIN_SLICE and n["N1"] + n["I1"] >= se.MIN_SLICE:
            rows[name] = draws
        print(f"[{slug}] {name} flag_I0:", {h: res["point"][h]["flag_I0"] for h in res["point"]}, flush=True)
    macro = {}
    for h in ("G", "P", "GP"):
        md = {}
        for k in ("auc", "subgroup_auc", "bpsn_auc", "bnsp_auc", "flag_I0", "flag_N0"):
            pts = [out["sets"][s]["diff_vs_B"][h][k][0] for s in rows]
            pts = [p for p in pts if p is not None]
            boot = np.nanmean(np.stack([rows[s][h][k].values for s in rows]), axis=0)
            md[k] = [round(float(np.mean(pts)), 3) if pts else None] + se.ci(boot)
        macro[h] = md
    out["macro_sets"], out["macro_diff_vs_B"] = list(rows), macro
    json.dump(out, open(os.path.join(enc, "repair2_all.json" if keep_all else "repair2.json"), "w"), indent=1)
    print(f"[{slug}] macro:", json.dumps(macro), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
