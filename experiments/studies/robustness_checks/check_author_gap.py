"""Robustness check, ruling out lexical and construction shortcuts in CMCS:
(1) the CMCS probe-head gap for all 11 classifiers with folds grouped by AUTHOR instead of by target word,
    so the probe is never trained on the wording of the author it is tested on. Same probe (nested layer
    choice, 3 fold seeds averaged, probe_controls.nested), same head scores (census_cmcs_scores.json) and the
    same pair bootstrap as gap_ci.py. Pairs without an author record get a fold group of their own, as in
    check_cmcs_artefacts.py. Author IDs are fold groups only, never printed.
(2) simple baselines on all CMCS sentences: sentence length (characters, tokens) as a score, and a
    target-word-only score (both sentences of a pair share the word, so it cannot separate them).
Writes out/check_author_gap.json."""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
REL = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))
SNAP = os.path.join(ROOT, "paper_pipeline", "data", "cmcs", REL["datasets"]["cmcs"])
RES = os.path.join(ROOT, "paper_pipeline", "results", REL["release"])
os.environ["RP_DATA_DIR"] = SNAP
os.environ["RP_OUT_DIR"] = os.path.join(RES, "out")
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "repr_probe"))
import probe_controls as PC  # noqa: E402
from probe1 import word_groups  # noqa: E402
_folds = PC.folds
# single-language external classifiers can have fewer than 5 authors: use one fold per group then
PC.folds = lambda y, g, seed, k=5: _folds(y, g, seed, min(k, len(np.unique(g))))
OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
M = {"mBERT": "bert-base-multilingual-cased", "XLM-R base": "xlm-roberta-base", "Glot500": "glot500-base",
     "AfriBERTa": "afriberta_large", "AfroXLMR base": "afro-xlmr-base", "AfroXLMR-Social": "afroxlmr-social",
     "uhhlt (ext)": "ext_uhhlt-Amharic-HSD", "TiRoBERTa (ext)": "ext_TiRoBERTa-abuse",
     "textdetox Glot500 (ext)": "ext_textdetox-glot500", "textdetox XLM-R-L (ext)": "ext_textdetox-xlmr-large",
     "mmBERT (ext)": "ext_mmBERT-multiling"}
B = 1000


def boot(y, pp, ph, unit, seed=53):
    rng = np.random.default_rng(seed)
    u = np.unique(unit); ix = {q: np.where(unit == q)[0] for q in u}
    a = lambda i: (roc_auc_score(y[i], pp[i]), roc_auc_score(y[i], ph[i]))
    bs = np.array([a(np.concatenate([ix[q] for q in rng.choice(u, len(u))])) for _ in range(B)])
    p0, h0 = a(np.arange(len(y)))
    ci = lambda v: [float(x) for x in np.percentile(v, [2.5, 97.5])]
    return {"probe": float(p0), "head": float(h0), "gap": float(p0 - h0), "n": int(len(y)),
            "ci": {"probe": ci(bs[:, 0]), "gap": ci(bs[:, 0] - bs[:, 1])}}


def main():
    path = os.path.join(OUT, "check_author_gap.json")
    res = json.load(open(path)) if os.path.exists(path) else {"release": REL["release"], "models": {}}
    raw = json.load(open(os.path.join(SNAP, "coded_terms_raw.json"), encoding="utf-8"))
    app = {a["id"]: a for a in json.load(open(os.path.join(SNAP, "app_terms.json"), encoding="utf-8"))}
    aut = {i: (app[r["app_id"]]["author"] if r.get("app_id") in app else f"unknown{i}") for i, r in enumerate(raw)}
    code = {a: f"A{k}" for k, a in enumerate(sorted(set(aut.values())))}
    S = json.load(open(os.path.join(RES, "census", "census_cmcs_scores.json")))

    # (2) simple baselines on the full CMCS set
    ex = json.load(open(os.path.join(SNAP, "probe_dataset.json"), encoding="utf-8"))
    y = np.array([int(e["label"]) for e in ex])
    nchar = np.array([len(e["sentence"]) for e in ex]); ntok = np.array([len(e["sentence"].split()) for e in ex])
    word = {}
    tw = np.array([word.setdefault(e.get("target_word") or e["sentence"][int(e["char_start"]):int(e["char_end"])],
                                   len(word)) for e in ex])
    base = {"length_chars": roc_auc_score(y, nchar), "length_tokens": roc_auc_score(y, ntok),
            "n": int(len(y))}
    # target word only: the pair's shared word gets the same score in both sentences; score it by the share
    # of hateful sentences among OTHER pairs with the same word (leave-pair-out), else 0.5
    pid = np.array([str(e["pair_id"]) for e in ex])
    s = np.full(len(y), 0.5)
    for i in range(len(y)):
        m = (tw == tw[i]) & (pid != pid[i])
        if m.any():
            s[i] = y[m].mean()
    base["target_word_only"] = roc_auc_score(y, s)
    res["baselines"] = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in base.items()}
    print("baselines", res["baselines"], flush=True)

    # (1) author-grouped probe vs head, all 11 classifiers
    for name, slug in M.items():
        if name in res["models"]:
            continue
        d = np.load(os.path.join(PC.OUT, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        hs = dict(zip(S[name]["ids"], S[name]["p"]))
        keep = np.array([i in hs and hs[i] is not None for i in d["ids"]])
        X, yy, ids, pids = d["X"][keep], d["labels"].astype(int)[keep], d["ids"][keep], d["pair_ids"][keep]
        ph = np.array([hs[i] for i in ids], dtype=float)
        unit = np.array([str(q) for q in pids])
        r = {"n_author_groups": int(len(set(code[aut[int(q)]] for q in pids)))}
        for gname, G in (("word", word_groups(pids)), ("author", np.array([code[aut[int(q)]] for q in pids]))):
            pp = np.mean([PC.nested(X, yy, G, sd)[0] for sd in PC.SEEDS], 0)
            r[gname] = boot(yy, pp, ph, unit)
        res["models"][name] = r
        json.dump(res, open(path, "w"), indent=1)
        w, a = r["word"], r["author"]
        print(f"{name:24} head {a['head']:.2f} | word probe {w['probe']:.2f} gap {w['gap']:+.2f} "
              f"{np.round(w['ci']['gap'], 2)} | author probe {a['probe']:.2f} gap {a['gap']:+.2f} "
              f"{np.round(a['ci']['gap'], 2)}", flush=True)
    g = [m["author"]["ci"]["gap"][0] > 0 for m in res["models"].values()]
    res["summary_min_author_groups"] = min(m.get("n_author_groups", 99) for m in res["models"].values())
    res["summary"] = {"n": len(g), "author_gap_ci_above_zero": int(sum(g)),
                      "author_probe_min": min(m["author"]["probe"] for m in res["models"].values()),
                      "author_probe_max": max(m["author"]["probe"] for m in res["models"].values()),
                      "author_drop_max": max(m["word"]["probe"] - m["author"]["probe"] for m in res["models"].values()),
                      "author_gap_min": min(m["author"]["gap"] for m in res["models"].values()),
                      "author_gap_max": max(m["author"]["gap"] for m in res["models"].values())}
    json.dump(res, open(path, "w"), indent=1)
    print("summary", res["summary"], flush=True)


if __name__ == "__main__":
    main()
