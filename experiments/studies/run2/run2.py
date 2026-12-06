"""Run 2: which head-only change reduces over-flagging on real posts the head never saw?

Frozen deployed body (cached mean-pooled features, error_scope enc/<slug>/feats.npy, aligned with the release
texts.parquet), standardised on AfriHate train. Head: torch MLP 768-256-1 (repair2.train_head), 3 seeds, seed-mean
probability. Labels: published only (binary toxic). No LLM labels anywhere.
Arms
  B   AfriHate train (the deployed recipe)
  D   B scores, separate thresholds for posts that name a listed group and posts that do not
  R   B scores, unlabelled recalibration: in each evaluation dataset the threshold is the score quantile that flags
      the same share of posts as B flags on the AfriHate dev half (prior matching; uses no target labels)
  P   product of experts (Clark et al. 2019): bias-only logistic regression on lexicon features (which listed group
      is named; whether the PeaceTech / CIR lexicon matches; language) fitted on the training rows; head trained on
      main + bias logit; main logit only at test
  M   AfriHate train + the other public datasets' posts (published labels)
  MP  M with the product of experts
  Ms  M with the added datasets' labels shuffled within dataset (control: same texts, no label signal)
Folds
  within  each public dataset split 80/20 at random (seed 0); M trains on AfriHate + all 80% parts; evaluated on the
          20% parts
  lodo    family held out: {EthioHate-am, uhhlt} | {EthioHate-or} | {Afaan Oromoo HS} | {TiALD}; M trains on AfriHate +
          the other families; evaluated on the held-out family (TiALD held out = no added Tigrinya data)
Thresholds: per language, 90th percentile of each head's scores on benign posts of a fixed random half of AfriHate
test (dev half, seed 21); the other half reports AfriHate AUC retention. Public duplicates and an external body's own
training data are never evaluated. Usage: python run2.py <slug>  -> out/<slug>.json"""
import json, os, sys
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: results/<release>/run2 when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "run2") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = os.environ.get("ES_OUT_DIR") or os.path.join(ROOT, "paper_pipeline", "results", "release-4c8ad985", "error_scope")
sys.path.insert(0, os.path.join(HERE, "..", "error_scope"))
sys.path.insert(0, os.path.join(HERE, "..", "identity_skew"))
sys.path.insert(0, os.path.join(HERE, "..", "collection_bias"))
from repair2 import train_head  # noqa: E402
from common import groups_named, TERMS  # noqa: E402
from e1_lexicon_reach import matcher  # noqa: E402

SEEDS = (0, 1, 2)
LANGS = ("amharic", "oromo", "tigrinya")
CELLS = {"EthioHate-am": ("ethiohate", "amharic"), "uhhlt": ("uhhlt", "amharic"), "EthioHate-or": ("ethiohate", "oromo"),
         "AfaanOromoo-HS": ("oromo7", "oromo"), "TiALD": ("tiald", "tigrinya")}
FAMILIES = [["EthioHate-am", "uhhlt"], ["EthioHate-or"], ["AfaanOromoo-HS"], ["TiALD"]]
SEEN = {"textdetox-xlmr-large": "textdetox"}
B_REPS = 1000


def lexicon_feats(t):
    L = json.load(open(os.path.join(os.path.join(os.environ["PAPER_RESULTS"], "collection_bias") if os.environ.get("PAPER_RESULTS") else os.path.join(HERE, "..", "collection_bias", "out"), "lexicons.json")))
    groups = sorted({g for d in TERMS.values() for g in d})
    F = np.zeros((len(t), len(groups) + 2 + len(LANGS)), np.float32)
    big = {k: matcher([x["term"] for x in v]) for k, v in L.items()}
    for i, (x, lg) in enumerate(zip(t.text.values, t.lang.values)):
        for g in groups_named(x, lg) if lg in LANGS else []:
            F[i, groups.index(g)] = 1
        for j, k in enumerate(("peacetech", "cir")):
            F[i, len(groups) + j] = float(big[k](x))
        if lg in LANGS:
            F[i, len(groups) + 2 + LANGS.index(lg)] = 1
    return F


def dev_mask(t):
    rng = np.random.default_rng(21)
    dev = np.zeros(len(t), bool)
    for lg in LANGS:
        idx = np.where((t.set == "afri_test").values & (t.lang == lg).values)[0]
        dev[rng.permutation(idx)[: len(idx) // 2]] = True
    return dev


def metrics(y, named, flag, score):
    ben, tox = y == 0, y == 1
    f = lambda m: float(flag[m].mean()) if m.any() else np.nan
    return {"flag_benign": f(ben), "flag_benign_named": f(ben & named), "flag_benign_none": f(ben & ~named),
            "recall": f(tox), "auc": float(roc_auc_score(y, score)) if 0 < y.mean() < 1 else np.nan}


def main(slug):
    torch.set_num_threads(int(os.environ.get("THREADS", "3")))
    t = pd.read_parquet(os.path.join(REL, "texts.parquet"))
    t["text"] = t.text.astype(str)
    X = np.load(os.path.join(REL, "enc", slug, "feats.npy")).astype(np.float32)
    tr = (t.set == "afri_train").values
    X = StandardScaler().fit(X[tr]).transform(X).astype(np.float32)
    y_all = t.gold.values.astype(int)
    dup = t["dup"].fillna(False).astype(bool).values
    grp = SEEN.get(slug)
    own = t.seen_by.fillna("").str.contains(grp).values if grp else np.zeros(len(t), bool)
    named = np.array([len(groups_named(x, lg)) > 0 if lg in LANGS else False for x, lg in zip(t.text, t.lang)])
    print(f"[{slug}] lexicon features...", flush=True)
    Lx = lexicon_feats(t)
    dev = dev_mask(t); hold = (t.set == "afri_test").values & ~dev
    cell_of = np.full(len(t), "", object)
    for name, (st, lg) in CELLS.items():
        cell_of[((t.set == st) & (t.lang == lg)).values & ~dup] = name
    rng0 = np.random.default_rng(0)
    part80 = rng0.random(len(t)) < 0.8

    def thresholds(p, by_named=False):
        th = {}
        for lg in LANGS:
            m = dev & (t.lang == lg).values & (y_all == 0)
            if by_named:
                for nm in (True, False):
                    mm = m & (named == nm)
                    th[(lg, nm)] = float(np.quantile(p[mm], 0.9)) if mm.sum() >= 20 else float(np.quantile(p[m], 0.9))
            else:
                th[lg] = float(np.quantile(p[m], 0.9))
        return th

    def fit(train_rows, labels, use_bias, seed_set=SEEDS):
        b = np.zeros(len(t), np.float32)
        if use_bias:
            lr = LogisticRegression(C=1.0, max_iter=2000).fit(Lx[train_rows], labels)
            b = lr.decision_function(Lx).astype(np.float32)
        w = np.ones(train_rows.sum(), np.float32)
        return np.mean([train_head(X[train_rows], labels, w, b[train_rows], s, X) for s in seed_set], axis=0)

    # AfriHate-only heads (fold-independent)
    S = {"B": fit(tr, y_all[tr], False), "P": fit(tr, y_all[tr], True)}
    print(f"[{slug}] B, P trained", flush=True)
    folds = {"within": (part80, [[c] for c in CELLS], ~part80)}
    for fam in FAMILIES:
        folds["lodo:" + "+".join(fam)] = (None, [fam], None)
    out = {"slug": slug, "afri_hold_auc": {}, "folds": {}}
    for fname, (p80, eval_groups, evalpart) in folds.items():
        if fname == "within":
            add = (cell_of != "") & p80
            ev_rows = (cell_of != "") & ~p80
        else:
            fam = eval_groups[0]
            add = (cell_of != "") & ~np.isin(cell_of, fam)
            ev_rows = np.isin(cell_of, fam)
        rows = tr | add
        lab = y_all.copy()
        heads = dict(S)
        heads["M"] = fit(rows, lab[rows], False)
        heads["MP"] = fit(rows, lab[rows], True)
        sh = lab.copy(); r = np.random.default_rng(5)
        for name in CELLS:
            m = add & (cell_of == name)
            sh[m] = r.permutation(sh[m])
        heads["Ms"] = fit(rows, sh[rows], False)
        print(f"[{slug}] {fname}: M, MP, Ms trained", flush=True)
        if fname.startswith("lodo"):
            np.savez(os.path.join(OUTDIR, f"{slug}__{fname.replace(':', '_')}.npz"),
                     y=y_all[ev_rows & ~own], named=named[ev_rows & ~own], cell=cell_of[ev_rows & ~own].astype(str),
                     **{h: p[ev_rows & ~own] for h, p in heads.items()})
        th = {h: thresholds(p) for h, p in heads.items()}
        thD = thresholds(S["B"], by_named=True)
        res = {}
        for cname in sorted(set(cell_of[ev_rows]) - {""}):
            lg = CELLS[cname][1]
            m = ev_rows & (cell_of == cname) & ~own
            y, nm = y_all[m], named[m]
            flags, scores = {}, {}
            for h, p in heads.items():
                flags[h] = p[m] > th[h][lg]; scores[h] = p[m]
            flags["D"] = np.where(nm, S["B"][m] > thD[(lg, True)], S["B"][m] > thD[(lg, False)]); scores["D"] = S["B"][m]
            dv = dev & (t.lang == lg).values
            share = float((S["B"][dv] > th["B"][lg]).mean())
            flags["R"] = S["B"][m] > np.quantile(S["B"][m], 1 - share); scores["R"] = S["B"][m]
            point = {h: metrics(y, nm, flags[h], scores[h]) for h in flags}
            # diagnostic only (uses evaluation labels): each head's threshold set so its recall equals B's recall here;
            # separates better ranking from a shifted operating point
            recB = point["B"]["recall"]
            for h in ("B", "P", "M", "MP", "Ms"):
                q = np.quantile(scores[h][y == 1], 1 - recB) if recB > 0 else np.inf
                fm = scores[h] > q
                point[h]["mr_flag_benign"] = float(fm[y == 0].mean())
                point[h]["mr_flag_benign_named"] = float(fm[(y == 0) & nm].mean()) if ((y == 0) & nm).any() else np.nan
                bn = (y == 0) & nm
                point[h]["auc_named_benign_vs_toxic"] = (float(roc_auc_score(np.r_[np.zeros(bn.sum()), np.ones((y == 1).sum())],
                                                         np.r_[scores[h][bn], scores[h][y == 1]])) if bn.any() else np.nan)
            rng = np.random.default_rng(13); n = len(y)
            draws = {h: [] for h in flags}
            for _ in range(B_REPS):
                ix = rng.integers(0, n, n)
                base = {k: v for k, v in zip(("fb", "fbn", "rc"), (flags["B"][ix][y[ix] == 0].mean(),
                        flags["B"][ix][(y[ix] == 0) & nm[ix]].mean(), flags["B"][ix][y[ix] == 1].mean()))}
                for h in flags:
                    f = flags[h][ix]
                    draws[h].append((f[y[ix] == 0].mean() - base["fb"], f[(y[ix] == 0) & nm[ix]].mean() - base["fbn"],
                                     f[y[ix] == 1].mean() - base["rc"]))
            ci = {h: {k: list(np.nanpercentile(np.array(d)[:, i], [2.5, 97.5])) for i, k in
                      enumerate(("d_flag_benign", "d_flag_benign_named", "d_recall"))} for h, d in draws.items()}
            res[cname] = {"n": int(m.sum()), "n_benign_named": int(((y == 0) & nm).sum()), "point": point, "ci_vs_B": ci}
            print(f"[{slug}] {fname} {cname}: " + " ".join(
                f"{h} fb={point[h]['flag_benign']:.3f} fbn={point[h]['flag_benign_named']:.3f} rec={point[h]['recall']:.3f}"
                for h in ("B", "D", "R", "P", "M", "MP", "Ms")), flush=True)
        out["folds"][fname] = res
        out["afri_hold_auc"][fname] = {h: float(roc_auc_score(y_all[hold], p[hold])) for h, p in heads.items()}
        json.dump(out, open(os.path.join(OUTDIR, f"{slug}.json"), "w"), indent=1, default=float)
    print(f"[{slug}] RUN2_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
