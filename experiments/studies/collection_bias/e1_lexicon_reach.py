"""E1: would keyword collection retrieve implicit hate?
For two published Ethiopian keyword lists (build_lexicons.py), the share of texts containing at least one listed form:
  - CMCS hostile (figurative) sentences and CMCS literal sentences (same target words), per language;
  - published-toxic and published-benign posts of each public dataset (duplicates removed).
Also: the share of CMCS target words that are themselves on each list.
Support for 'keyword collection under-samples implicit hate' (rule fixed in 21 §8): CMCS hostile hit rate under half
the published-toxic hit rate, 95% bootstrap CI of the ratio below 1. No LLM, no annotation.
Writes out/e1.json."""
import json, os, re
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: results/<release>/collection_bias when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "collection_bias") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TEXTS = os.path.join(os.environ.get("ES_OUT_DIR") or os.path.join(ROOT, "paper_pipeline", "results", "release-4c8ad985", "error_scope"), "texts.parquet")
CM = os.path.join(ROOT, "paper_pipeline", "data", "cmcs")
CMCS = os.path.join(CM, open(os.path.join(CM, "CURRENT")).read().strip(), "probe_dataset.json")
CELLS = [("ethiohate", "amharic", "EthioHate-am"), ("uhhlt", "amharic", "uhhlt"), ("ethiohate", "oromo", "EthioHate-or"),
         ("oromo7", "oromo", "AfaanOromoo-HS"), ("tiald", "tigrinya", "TiALD")]
B = 2000
rng = np.random.default_rng(17)


def matcher(forms):
    geez = sorted({f for f in forms if not f[0].isascii()}, key=len, reverse=True)
    lat = sorted({f.lower() for f in forms if f[0].isascii()}, key=len, reverse=True)
    pg = re.compile("|".join(map(re.escape, geez))) if geez else None
    pl = re.compile(r"(?<![a-z'])(?:%s)" % "|".join(map(re.escape, lat))) if lat else None
    return lambda t: bool((pg and pg.search(t)) or (pl and pl.search(t.lower())))


def rate_ci(h):
    h = np.asarray(h, float)
    bs = [h[rng.integers(0, len(h), len(h))].mean() for _ in range(B)]
    return [float(h.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]


def ratio_ci(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    bs = []
    for _ in range(B):
        x, y = a[rng.integers(0, len(a), len(a))].mean(), b[rng.integers(0, len(b), len(b))].mean()
        bs.append(x / y if y > 0 else np.nan)
    return [float(a.mean() / b.mean()) if b.mean() > 0 else None, *map(float, np.nanpercentile(bs, [2.5, 97.5]))]


def main():
    L = json.load(open(os.path.join(OUTDIR, "lexicons.json")))
    M = {k: matcher([x["term"] for x in v]) for k, v in L.items()}
    t = pd.read_parquet(TEXTS)
    t["text"] = t.text.astype(str)
    cm = pd.DataFrame(json.load(open(CMCS)))
    # all pairs of the snapshot, the same set as the rest of the paper (sections 3 and 5.2)
    cm["label"] = cm.label.astype(int)
    res = {"n_forms": {k: len(v) for k, v in L.items()}, "cmcs": {}, "cells": {}, "compare": {}}
    for lex, f in M.items():
        for lg, g in cm.groupby("language"):
            hos = [f(x) for x in g[g.label == 1].sentence]
            lit = [f(x) for x in g[g.label == 0].sentence]
            words = g.target_word.unique()
            res["cmcs"][f"{lex}|{lg}"] = {"hostile": rate_ci(hos), "literal": rate_ci(lit), "n_pairs": len(hos),
                                         "target_word_on_list": float(np.mean([f(w) for w in words])), "n_words": len(words)}
        for st, lg, name in CELLS:
            c = t[(t.set == st) & (t.lang == lg) & ~t["dup"].fillna(False).astype(bool)]
            tox = [f(x) for x in c.text[c.gold == 1]]
            ben = [f(x) for x in c.text[c.gold == 0]]
            res["cells"][f"{lex}|{name}"] = {"toxic": rate_ci(tox), "benign": rate_ci(ben), "n_toxic": len(tox)}
            g = cm[cm.language == lg]
            hos = [f(x) for x in g[g.label == 1].sentence]
            res["compare"][f"{lex}|{name}"] = {"cmcs_hostile_over_toxic": ratio_ci(hos, tox)}
    json.dump(res, open(os.path.join(OUTDIR, "e1.json"), "w"), indent=1)
    p = lambda r: f"{r[0]:.2f} [{r[1]:.2f},{r[2]:.2f}]"
    for lex in M:
        print(f"\n### {lex} ({res['n_forms'][lex]} forms)")
        for lg in ("amharic", "oromo", "tigrinya"):
            r = res["cmcs"][f"{lex}|{lg}"]
            print(f"  CMCS {lg:9} hostile {p(r['hostile'])} literal {p(r['literal'])} target words on list "
                  f"{r['target_word_on_list']:.2f} (n pairs {r['n_pairs']})")
        for _, _, name in CELLS:
            r, cp = res["cells"][f"{lex}|{name}"], res["compare"][f"{lex}|{name}"]["cmcs_hostile_over_toxic"]
            print(f"  {name:15} toxic {p(r['toxic'])} benign {p(r['benign'])} | CMCS hostile / toxic "
                  f"{cp[0]:.2f} [{cp[1]:.2f},{cp[2]:.2f}]")


if __name__ == "__main__":
    main()
