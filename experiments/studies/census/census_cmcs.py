"""Section 5.2: the 11 working classifiers on CMCS at the same operating point as the census.

CMCS = native-speaker minimal pairs (current pipeline snapshot, probe_dataset.json; RP_DATA_DIR when run by
run_paper.py): the same word used literally (benign) and figuratively against a target (implicit hate).
Scores: each classifier's P(toxic) (internal AfriHate fine-tunes on all sentences; external classifiers only in their
model-card languages, calibrated as in fp_icb/icb_eval). Thresholds: the census dev-half thresholds (census.json,
10% false positives on benign posts of half of AfriHate test), per classifier and language.
Per classifier: share of implicit-hate sentences flagged (recall), share of literal sentences flagged, AUC, and the
share of pairs in which the hostile sentence scores above its literal twin. 95% CIs: 1,000 bootstrap resamples of
pairs. Writes census_cmcs.json and census_cmcs_scores.json (per-sentence scores)."""
import json, os
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
import census as CE
from census import OUTDIR, NAMES
import encode_census as EC

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
E = EC.E
LANGCELL = {"amharic": "EthioHate-am", "oromo": "EthioHate-or", "tigrinya": "TiALD"}
rng = np.random.default_rng(25)


def cmcs():
    d = os.environ.get("RP_DATA_DIR")
    if not d:
        base = os.path.join(ROOT, "paper_pipeline", "data", "cmcs")
        d = os.path.join(base, open(os.path.join(base, "CURRENT")).read().strip())
    return json.load(open(os.path.join(d, "probe_dataset.json")))


def stats(y, p, f, pid):
    hos, lit = y == 1, y == 0
    pairs = {}
    for yy, pp, q in zip(y, p, pid):
        pairs.setdefault(q, {})[int(yy)] = pp
    win = [v[1] > v[0] for v in pairs.values() if 0 in v and 1 in v]
    return {"recall": float(f[hos].mean()), "flag_literal": float(f[lit].mean()),
            "auc": float(roc_auc_score(y, p)), "pair_win": float(np.mean(win))}


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    X = cmcs()
    t, S = CE.load()
    dv = CE.dev_half(t)  # same draw as census.py (module rng, first use)
    TH = {}
    for k, sc in S.items():
        for lg, g in dv[dv.gold == 0].groupby("lang"):
            if all(x in sc for x in g.text):
                TH[(NAMES.get(k, k), lg)] = float(np.quantile([sc[x] for x in g.text], 0.9))
    C = json.load(open(os.path.join(OUTDIR, "census.json")))["cells"]
    for cn, lg in LANGCELL.items():
        for m, v in C[lg]["models"].items():
            assert abs(TH[(m, cn)] - v["threshold"]) < 1e-9, (m, cn)
    res = {"n_sentences": len(X), "n_pairs": len({e["pair_id"] for e in X}), "models": {},
           "thresholds": {f"{m}|{lg}": v for (m, lg), v in TH.items()}}  # AfriHate dev-half thresholds, all 11
    SC = {}
    jobs = [(s, "int") for s in E.MODELS if s not in EC.SKIP] + [(h, "ext") for h in E.EXTERNAL]
    for slug, kind in jobs:
        name = NAMES.get(slug.replace("/", "__"), slug)
        rows = X if kind == "int" else [e for e in X if e["language"] in E.EXT_LANGS.get(slug, list(E.CAL))]
        if not rows:
            continue
        if kind == "int":
            P = EC.internal(os.path.join(E.CKPT, slug), [e["sentence"] for e in rows], dev)
            keep = np.ones(len(rows), bool)
        else:
            _, ptox, _, mask, _ = E.run_external(slug, [{"text": e["sentence"], "language": e["language"]} for e in rows], dev)
            P, keep = np.array(ptox, float), np.array(mask, bool)
        rows = [e for e, k in zip(rows, keep) if k]; P = P[keep]
        thr = np.array([TH.get((name, e["language"]), np.nan) for e in rows])
        ok = ~np.isnan(thr)
        rows = [e for e, k in zip(rows, ok) if k]; P, thr = P[ok], thr[ok]
        if not rows:
            print("no threshold for", name); continue
        y = np.array([e["label"] for e in rows]); pid = np.array([e["pair_id"] for e in rows])
        F = P > thr
        SC[name] = {"ids": [e["id"] for e in rows], "p": P.tolist()}
        m = stats(y, P, F, pid)
        up = np.unique(pid); ix_of = {q: np.where(pid == q)[0] for q in up}
        bs = []
        for _ in range(1000):
            ix = np.concatenate([ix_of[q] for q in rng.choice(up, len(up))])
            bs.append(stats(y[ix], P[ix], F[ix], pid[ix]))
        m["ci"] = {k: list(map(float, np.percentile([b[k] for b in bs], [2.5, 97.5]))) for k in m}
        m["n"] = len(rows); m["langs"] = sorted({e["language"] for e in rows})
        res["models"][name] = m
        print(f"{name:26} n={len(rows):4} recall {m['recall']:.2f} literal {m['flag_literal']:.2f} AUC {m['auc']:.2f} "
              f"pair-win {m['pair_win']:.2f}", flush=True)
    ms = res["models"].values()
    res["macro"] = {k: float(np.mean([m[k] for m in ms])) for k in ("recall", "flag_literal", "auc", "pair_win")}
    json.dump(res, open(os.path.join(OUTDIR, "census_cmcs.json"), "w"), indent=1)
    json.dump(SC, open(os.path.join(OUTDIR, "census_cmcs_scores.json"), "w"))  # per-sentence P(toxic), for 5.3
    print("MACRO", res["macro"])


if __name__ == "__main__":
    main()
