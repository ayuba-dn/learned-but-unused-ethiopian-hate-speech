"""Run 1 analysis: production census of the 11 working classifiers.

Cells: EthioHate-am (minus posts shared with uhhlt), uhhlt (am), EthioHate-or, Afaan Oromoo HS (oromo7), TiALD (ti).
Labels: published (binary toxic). No LLM labels.
Threshold per classifier x language: 10% FPR on the benign posts of a fixed random half of AfriHate test ('dev
half', seed 21). The other half is never used here.
Per classifier x cell (posts in an external classifier's own training data removed):
  a  share of toxic posts naming a listed group (ICB group list; classifier-independent)
  b  flag rate of benign posts naming a group vs naming none, and their ratio
  c  miss rate of toxic posts (also split by naming a group / none)
  AUC
95% CIs: 1,000 bootstrap resamples of posts within cell. Macro summaries: mean over classifiers covering the cell
(each classifier one vote), and mean over cells of a language.
Native correction (existing 150-post check, score_llm_checks.json): share of apparent misses / flags whose published
label native speakers judged wrong, by language; applied as a multiplicative correction, reported beside the raw.
Writes out/census.json and prints a summary."""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: results/<release>/census when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = os.environ.get("CENSUS_OUT") or (os.path.join(os.environ["PAPER_RESULTS"], "census")
                                          if os.environ.get("PAPER_RESULTS") else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "identity_skew"))
from common import groups_named  # noqa: E402
B = 1000
rng = np.random.default_rng(21)
SEEN = {"uhhlt__": "uhhlt", "fgaim__": "tiroberta", "textdetox__": "textdetox"}
NAMES = {"bert-base-multilingual-cased": "mBERT", "xlm-roberta-base": "XLM-R base", "glot500-base": "Glot500",
         "afriberta_large": "AfriBERTa", "afro-xlmr-base": "AfroXLMR base", "AfroXLMR-Social": "AfroXLMR-Social",
         "uhhlt__amharic-hate-speech": "uhhlt (ext)", "fgaim__tiroberta-abusiveness-detection": "TiRoBERTa (ext)",
         "textdetox__glot500-toxicity-classifier": "textdetox Glot500 (ext)",
         "textdetox__xlmr-large-toxicity-classifier-v2": "textdetox XLM-R-L (ext)",
         "GhadeerALbadani__mmbert-Multilingual_detection_of_hate_speech": "mmBERT (ext)"}
CELLS = [("ethiohate", "amharic", "EthioHate-am"), ("uhhlt", "amharic", "uhhlt"), ("ethiohate", "oromo", "EthioHate-or"),
         ("oromo7", "oromo", "AfaanOromoo-HS"), ("tiald", "tigrinya", "TiALD")]
CHECK = os.path.join(ROOT, "experiments", "studies", "error_scope", "human_check", "out", "score_llm_checks.json")


def load():
    t = pd.read_parquet(os.path.join(OUTDIR, "texts.parquet"))
    t["G"] = [groups_named(x, lg) for x, lg in zip(t.text, t.lang)]
    t["named"] = t.G.map(len) > 0
    S = {}
    for f in sorted(os.listdir(os.path.join(OUTDIR, "scores"))):
        z = np.load(os.path.join(OUTDIR, "scores", f), allow_pickle=True)
        S[f[:-4]] = dict(zip(z["texts"], z["P"]))
    return t, S


def dev_half(t):
    a = t[t.set == "afri_test"].reset_index(drop=True)
    pick = np.zeros(len(a), bool)
    for lg, g in a.groupby("lang"):
        idx = g.index.values; pick[rng.permutation(idx)[: len(idx) // 2]] = True
    return a[pick]


def stats(y, p, named):
    hate, ben = y == 1, y == 0
    r = lambda m: float(p[m].mean()) if m.any() else np.nan
    bn, b0 = r(ben & named), r(ben & ~named)
    return {"flag_benign": r(ben), "flag_benign_named": bn, "flag_benign_none": b0,
            "flag_ratio": bn / b0 if b0 and b0 > 0 else np.nan,
            "miss": 1 - r(hate), "miss_named": 1 - r(hate & named), "miss_none": 1 - r(hate & ~named)}


def main():
    t, S = load()
    dv = dev_half(t)
    chk = json.load(open(CHECK))["audit"]
    res = {"cells": {}, "n_classifiers": len(S), "classifiers": [NAMES.get(k, k) for k in S]}
    for st, lg, cname in CELLS:
        c = t[(t.set == st) & (t.lang == lg)].reset_index(drop=True)
        y, named = c.gold.values.astype(int), c.named.values
        cell = {"n": len(c), "n_toxic": int(y.sum()), "prevalence_toxic": float(y.mean()),
                "a_toxic_naming_group": float(named[y == 1].mean()), "benign_naming_group": float(named[y == 0].mean()),
                "models": {}}
        # bootstrap indices shared across classifiers
        boots = [rng.integers(0, len(c), len(c)) for _ in range(B)]
        cell["a_ci"] = list(np.percentile([named[b][y[b] == 1].mean() for b in boots], [2.5, 97.5]))
        for k, sc in S.items():
            dvl = dv[dv.lang == lg]
            if not all(x in sc for x in dvl.text[:5]) or not all(x in sc for x in c.text[:5]):
                continue
            grp = next((v for pre, v in SEEN.items() if k.startswith(pre)), None)
            keep = np.array([x in sc and not (grp and isinstance(sb, str) and grp in sb) for x, sb in zip(c.text, c.seen_by)])
            if keep.mean() < 0.5:
                continue
            thr = float(np.quantile([sc[x] for x, g in zip(dvl.text, dvl.gold) if g == 0], 0.9))
            P = np.array([sc.get(x, np.nan) for x in c.text], float)
            yk, nk, Pk = y[keep], named[keep], P[keep]
            F = (Pk > thr).astype(float)
            m = stats(yk, F, nk)
            m["auc"] = float(roc_auc_score(yk, Pk)) if 0 < yk.mean() < 1 else np.nan
            m["n"] = int(keep.sum()); m["threshold"] = thr
            pos = np.full(len(c), -1); pos[np.where(keep)[0]] = np.arange(keep.sum())
            bs = []
            for b in boots:
                bb = pos[b]; bb = bb[bb >= 0]
                bs.append(stats(yk[bb], F[bb], nk[bb]))
            m["ci"] = {q: list(np.nanpercentile([s_[q] for s_ in bs], [2.5, 97.5])) for q in m if q in bs[0]}
            cell["models"][NAMES.get(k, k)] = m
        ms = cell["models"].values()
        macro = {q: float(np.nanmean([m[q] for m in ms])) for q in ["flag_benign", "flag_benign_named",
                 "flag_benign_none", "flag_ratio", "miss", "miss_named", "miss_none", "auc"]}
        macro["n_models"] = len(cell["models"])
        macro["n_ratio_ci_above_1"] = int(sum(m["ci"]["flag_ratio"][0] > 1 for m in ms))
        w = chk[lg]
        macro["native_fn_label_wrong"] = w["FN_published_label_wrong_human"]
        macro["native_fp_label_wrong"] = w["FP_published_label_wrong_human"]
        macro["miss_confirmed"] = macro["miss"] * (1 - w["FN_published_label_wrong_human"])
        macro["flag_confirmed"] = macro["flag_benign"] * (1 - w["FP_published_label_wrong_human"])
        cell["macro"] = macro
        res["cells"][cname] = cell
        print(f"\n== {cname} n={len(c)} toxic={y.mean():.2f} | a: toxic naming group {cell['a_toxic_naming_group']:.2f}"
              f" (benign {cell['benign_naming_group']:.2f})")
        for nm, m in cell["models"].items():
            print(f"  {nm:26} AUC {m['auc']:.2f} flag {m['flag_benign']:.2f} named {m['flag_benign_named']:.2f}"
                  f" none {m['flag_benign_none']:.2f} ratio {m['flag_ratio']:.2f} [{m['ci']['flag_ratio'][0]:.2f},"
                  f"{m['ci']['flag_ratio'][1]:.2f}] miss {m['miss']:.2f}")
        print("  MACRO", {k: round(v, 3) if isinstance(v, float) else v for k, v in macro.items()})
    json.dump(res, open(os.path.join(OUTDIR, "census.json"), "w"), indent=1, default=float)
    print("wrote out/census.json")


if __name__ == "__main__":
    main()
