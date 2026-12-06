"""E1 control for length: CMCS sentences are short, posts are longer, and longer texts contain listed words more often.
For each language, toxic and benign posts are reweighted to the CMCS hostile token-length distribution (bins of
whitespace tokens: 1-5, 6-8, 9-12, 13-20, 21+) and the hit rate recomputed. Also: hit rate on CMCS hostile sentences
counting only the target word (the hostile cue), versus any listed word. Writes out/e1_length.json."""
import json, os
import numpy as np
import pandas as pd
from e1_lexicon_reach import matcher, TEXTS, CMCS, CELLS, HERE, OUTDIR
BINS = [0, 5, 8, 12, 20, 10**6]


def main():
    L = json.load(open(os.path.join(OUTDIR, "lexicons.json")))
    t = pd.read_parquet(TEXTS); t["text"] = t.text.astype(str)
    cm = pd.DataFrame(json.load(open(CMCS))); cm["label"] = cm.label.astype(int)
    nb = lambda s: np.digitize(len(s.split()), BINS[1:-1], right=True)
    res = {}
    for lex, v in L.items():
        f = matcher([x["term"] for x in v])
        for st, lg, name in CELLS:
            g = cm[(cm.language == lg) & (cm.label == 1)]
            w = pd.Series([nb(x) for x in g.sentence]).value_counts(normalize=True)
            c = t[(t.set == st) & (t.lang == lg) & ~t["dup"].fillna(False).astype(bool)].copy()
            c["bin"] = [nb(x) for x in c.text]; c["hit"] = [f(x) for x in c.text]
            out = {}
            for y, lab in ((1, "toxic"), (0, "benign")):
                d = c[c.gold == y]; r = d.groupby("bin").hit.mean()
                out[lab + "_len_matched"] = float(sum(w.get(b, 0) * r.get(b, np.nan) for b in w.index if b in r.index)
                                                  / sum(w.get(b, 0) for b in w.index if b in r.index))
            out["cmcs_hostile_any"] = float(np.mean([f(x) for x in g.sentence]))
            out["cmcs_hostile_target_word"] = float(np.mean([f(x) for x in g.target_word]))
            out["cmcs_len_bins"] = {int(k): round(float(x), 2) for k, x in w.items()}
            res[f"{lex}|{name}"] = out
            print(f"{lex:9} {name:15} toxic(len-matched) {out['toxic_len_matched']:.2f} benign(len-matched) "
                  f"{out['benign_len_matched']:.2f} | CMCS hostile any {out['cmcs_hostile_any']:.2f} "
                  f"target word {out['cmcs_hostile_target_word']:.2f}")
    json.dump(res, open(os.path.join(OUTDIR, "e1_length.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
