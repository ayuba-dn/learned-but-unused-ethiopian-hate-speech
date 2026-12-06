"""Robustness check: score the baseline (B) and retrained (MP) heads of Run 2 on the
posts whose label native speakers checked (release llm_checks snapshot; Amharic labels from the live read in
check_native_split.py are not used here, release snapshot only), so the retraining result does not rest only on the
published labels.
Rows are rebuilt exactly as run2.py saves them (texts.parquet order, eval rows of the left-out family, minus seen data),
matched to checked posts by exact text. Thresholds: each head's 90th percentile of published-benign scores in the cell
(a matched in-cell flag rate; the AfriHate dev scores that the paper uses are not saved in the npz).
Per encoder: of the checked posts the native speakers judged not hate, the share each head flags; of those judged hate,
the share each head flags. Small n; counts reported. Writes out/check_native_retrain.json."""
import collections, glob, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RELJ = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))
RES = os.path.join(ROOT, "paper_pipeline", "results", RELJ["release"])
sys.path.insert(0, HERE)
import check_native_split as NS  # noqa: E402
OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)
CELLS = {"EthioHate-am": ("ethiohate", "amharic"), "uhhlt": ("uhhlt", "amharic"), "EthioHate-or": ("ethiohate", "oromo"),
         "AfaanOromoo-HS": ("oromo7", "oromo"), "TiALD": ("tiald", "tigrinya")}
FAM = {"EthioHate-am+uhhlt": ["EthioHate-am", "uhhlt"], "EthioHate-or": ["EthioHate-or"],
       "AfaanOromoo-HS": ["AfaanOromoo-HS"], "TiALD": ["TiALD"]}
SEEN = {"textdetox-xlmr-large": "textdetox"}
norm = lambda s: " ".join(str(s).split())


def main():
    final, text = NS.human_labels()
    native = {}
    for eid, lab in final.items():
        native.setdefault(norm(text[eid]), set()).add("hate" if lab == "hate" else "not_hate")
    native = {k: v.pop() for k, v in native.items() if len(v) == 1}
    t = pd.read_parquet(os.path.join(RES, "error_scope", "texts.parquet"))
    t["text"] = t.text.astype(str)
    dup = t["dup"].fillna(False).astype(bool).values
    cell_of = np.full(len(t), "", object)
    for name, (st, lg) in CELLS.items():
        cell_of[((t.set == st) & (t.lang == lg)).values & ~dup] = name
    nt = t.text.map(norm).values
    res = {"release": RELJ["release"], "n_checked_posts": len(native),
           "n_in_any_cell": int(sum(1 for x, c in zip(nt, cell_of) if c and x in native))}
    for body in sorted({os.path.basename(f).split("__")[0] for f in glob.glob(os.path.join(RES, "run2", "*__lodo_*.npz"))}):
        grp = SEEN.get(body)
        own = t.seen_by.fillna("").str.contains(grp).values if grp else np.zeros(len(t), bool)
        agg = collections.defaultdict(lambda: [0, 0])  # (head, native) -> [flagged, n]
        for fam, cells in FAM.items():
            z = np.load(os.path.join(RES, "run2", f"{body}__lodo_{fam}.npz"), allow_pickle=True)
            rows = np.isin(cell_of, cells) & ~own
            assert rows.sum() == len(z["y"])
            texts, cl = nt[rows], z["cell"]
            for c in np.unique(cl):
                m = cl == c
                for h in ("B", "MP"):
                    p = z[h][m]
                    thr = np.quantile(p[z["y"][m] == 0], 0.9)
                    for x, s in zip(texts[m], p):
                        if x in native:
                            a = agg[(h, native[x])]; a[0] += int(s > thr); a[1] += 1
        r = {f"{h}_{lab}": {"flagged": v[0], "n": v[1], "share": round(v[0] / v[1], 3) if v[1] else None}
             for (h, lab), v in sorted(agg.items())}
        res[body] = r
        print(body, {k: (v["flagged"], v["n"]) for k, v in r.items()}, flush=True)
    json.dump(res, open(os.path.join(OUT, "check_native_retrain.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
