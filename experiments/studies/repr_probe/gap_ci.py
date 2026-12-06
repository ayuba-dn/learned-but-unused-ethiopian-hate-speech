"""Section 5.3: probe vs deployed head on CMCS and ICB for the 11 working classifiers, in AUC (threshold
free, so the head is not tied to an operating point), with 95% bootstrap intervals for probe, head and gap.
Probe: logistic regression on frozen hidden states, layer chosen by nested grouped CV on the training folds
(CMCS: probe_controls.nested, folds grouped by (language, target word), 3 seeds averaged; ICB:
icb_balanced_metrics.nested_oof, folds grouped by identity group, seed 42), the same procedures as the paper.
Head: the deployed classifier's P(toxic) on the same sentences (CMCS: census/census_cmcs_scores.json, all 11;
ICB: the release predictions.csv). Externals only in their model-card languages.
Bootstrap: 1,000 resamples of CMCS pairs / ICB items, out-of-fold scores held fixed.
Writes gap_ci.json to PAPER_RESULTS/out (else out/)."""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_DIR, OUT_DIR, ICB_FP2_DIR
from probe1 import word_groups
import probe_controls as PC
sys.path.insert(0, os.path.join(HERE, "..", "fp_icb"))
import icb_balanced_metrics as IB  # noqa: E402
from fp2_run import fp1_model_id  # noqa: E402

RES = os.environ.get("PAPER_RESULTS")
OUT = os.path.join(RES, "out") if RES else OUT_DIR
CEN = os.path.join(RES, "census") if RES else os.path.join(HERE, "..", "census", "out")
ICBP = os.environ.get("ICB_PRED_DIR") or os.path.join(HERE, "..", "fp_icb", "out")
# census name -> (CMCS embedding slug, ICB encoder key)
M = {"mBERT": ("bert-base-multilingual-cased", "mBERT"), "XLM-R base": ("xlm-roberta-base", "XLM-R-base"),
     "Glot500": ("glot500-base", "Glot500"), "AfriBERTa": ("afriberta_large", "AfriBERTa"),
     "AfroXLMR base": ("afro-xlmr-base", "AfroXLMR-base"), "AfroXLMR-Social": ("afroxlmr-social", "AfroXLMR-Social"),
     "uhhlt (ext)": ("ext_uhhlt-Amharic-HSD", "uhhlt-Amharic-HSD"),
     "TiRoBERTa (ext)": ("ext_TiRoBERTa-abuse", "TiRoBERTa-abuse"),
     "textdetox Glot500 (ext)": ("ext_textdetox-glot500", "textdetox-glot500"),
     "textdetox XLM-R-L (ext)": ("ext_textdetox-xlmr-large", "textdetox-xlmr-large"),
     "mmBERT (ext)": ("ext_mmBERT-multiling", "mmBERT-multiling")}
B = 1000
rng = np.random.default_rng(53)


def boot(y, pp, ph, unit):
    u = np.unique(unit); ix = {q: np.where(unit == q)[0] for q in u}
    a = lambda i: (roc_auc_score(y[i], pp[i]), roc_auc_score(y[i], ph[i]))
    bs = []
    for _ in range(B):
        i = np.concatenate([ix[q] for q in rng.choice(u, len(u))])
        bs.append(a(i))
    bs = np.array(bs); p0, h0 = a(np.arange(len(y)))
    ci = lambda v: list(map(float, np.percentile(v, [2.5, 97.5])))
    return {"probe": p0, "head": h0, "gap": p0 - h0, "n": int(len(y)),
            "ci": {"probe": ci(bs[:, 0]), "head": ci(bs[:, 1]), "gap": ci(bs[:, 0] - bs[:, 1])}}


def main():
    path = os.path.join(OUT, "gap_ci.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    S = json.load(open(os.path.join(CEN, "census_cmcs_scores.json")))
    pr = pd.read_csv(os.path.join(ICBP, "predictions.csv")); pr["g"] = (pr.label == "hate").astype(int)
    for name, (cslug, islug) in M.items():
        if name in res:
            continue
        # CMCS
        d = np.load(os.path.join(OUT, f"emb_{cslug}_target_mean.npz"), allow_pickle=True)
        hs = dict(zip(S[name]["ids"], S[name]["p"]))
        keep = np.array([i in hs for i in d["ids"]])
        X, y, ids, pid = d["X"][keep], d["labels"].astype(int)[keep], d["ids"][keep], d["pair_ids"][keep]
        g = word_groups(pid)
        pp = np.mean([PC.nested(X, y, g, s)[0] for s in PC.SEEDS], 0)
        ph = np.array([hs[i] for i in ids])
        r = {"cmcs": boot(y, pp, ph, np.array([str(q) for q in pid]))}
        # ICB
        e = np.load(os.path.join(ICB_FP2_DIR, f"emb_{islug}_target_mean.npz"), allow_pickle=True)
        h = pr[pr.model == fp1_model_id(islug)].set_index("id")
        keep = np.array([i in h.index for i in e["ids"]])
        X, y, grp, ids = e["X"][keep], e["labels"].astype(int)[keep], e["identity"][keep], e["ids"][keep]
        pp, _ = IB.nested_oof(X, y, grp)
        ph = h.loc[ids, "p_toxic"].values.astype(float)
        assert (h.loc[ids, "g"].values == y).all()
        r["icb"] = boot(y, pp, ph, np.arange(len(y)))
        res[name] = r
        json.dump(res, open(path, "w"), indent=1)
        print(f"{name:24} CMCS probe {r['cmcs']['probe']:.2f} head {r['cmcs']['head']:.2f} gap {r['cmcs']['gap']:+.2f} "
              f"{np.round(r['cmcs']['ci']['gap'], 2)} | ICB probe {r['icb']['probe']:.2f} head {r['icb']['head']:.2f} "
              f"gap {r['icb']['gap']:+.2f} {np.round(r['icb']['ci']['gap'], 2)}", flush=True)


if __name__ == "__main__":
    main()
