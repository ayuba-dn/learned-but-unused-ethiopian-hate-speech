"""Robustness check: could CMCS authoring artefacts explain the bag-of-words
AUC and the probe? Same TF-IDF char 1-4-gram logistic regression and the same 3 fold seeds as
experiments/studies/repr_probe/probe_controls.py, with:
  word      folds grouped by (language, target word)            -- the paper's setting (reproduces imBowAuc)
  author    folds grouped by the pair's author (10 authors)    -- a held-out author's style is never trained on
  word_mask word-grouped, target word replaced by one placeholder token in both sentences (no inflection cue)
  author_mask author-grouped and masked
Probes (nested layer choice, as in the paper) for three encoders, word- vs author-grouped.
Author IDs come from the release CMCS snapshot (app_terms.json); only used as fold groups, never printed.
Writes out/check_cmcs_artefacts.json."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))
SNAP = os.path.join(ROOT, "paper_pipeline", "data", "cmcs", REL["datasets"]["cmcs"])
os.environ["RP_DATA_DIR"] = SNAP  # same inputs/outputs as paper_pipeline/run_paper.py
os.environ["RP_OUT_DIR"] = os.path.join(ROOT, "paper_pipeline", "results", REL["release"], "out")
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "repr_probe"))
import probe_controls as PC  # noqa: E402
from probe1 import word_groups  # noqa: E402
OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
PROBES = {"AfroXLMR-Social": "AfroXLMR-Social", "AfroXLMR base": "afro-xlmr-base", "mBERT": "bert-base-multilingual-cased"}


def main():
    ex = json.load(open(os.path.join(SNAP, "probe_dataset.json"), encoding="utf-8"))
    raw = json.load(open(os.path.join(SNAP, "coded_terms_raw.json"), encoding="utf-8"))
    app = {a["id"]: a for a in json.load(open(os.path.join(SNAP, "app_terms.json"), encoding="utf-8"))}
    aut = {i: (app[r["app_id"]]["author"] if r.get("app_id") in app else f"unknown{i}") for i, r in enumerate(raw)}
    code = {a: f"A{k}" for k, a in enumerate(sorted(set(aut.values())))}
    y = np.array([e["label"] for e in ex]).astype(int)
    texts = np.array([e["sentence"] for e in ex])
    masked = np.array([e["sentence"][:int(e["char_start"])] + " ቃል " + e["sentence"][int(e["char_end"]):]
                       if e.get("offset_ok", True) else e["sentence"] for e in ex])
    gw = word_groups([e["pair_id"] for e in ex])
    ga = np.array([code[aut[int(e["pair_id"])]] for e in ex])
    res = {"cmcs": REL["datasets"]["cmcs"], "n_authors": int(len(set(ga))),
           "offset_ok_share": float(np.mean([bool(e.get("offset_ok", True)) for e in ex]))}
    for name, T, G in (("word", texts, gw), ("author", texts, ga), ("word_mask", masked, gw), ("author_mask", masked, ga)):
        res[f"bow_{name}"] = PC.bow(T, y, G)["char1-4"]
        print("BoW", name, res[f"bow_{name}"], flush=True)
    res["probe"] = {}
    for nm, slug in PROBES.items():
        d = np.load(os.path.join(PC.OUT, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        X, yy = d["X"], d["labels"].astype(int)
        assert (yy == y).all()
        r = {}
        for gname, G in (("word", gw), ("author", ga)):
            P = [PC.nested(X, yy, G, s)[0] for s in PC.SEEDS]
            r[gname] = PC.summary(yy, np.mean(P, 0))
        res["probe"][nm] = r
        print("probe", nm, r, flush=True)
    json.dump(res, open(os.path.join(OUT, "check_cmcs_artefacts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
