"""Controls for the CMCS and ICB probe-vs-head comparison.
(1) Layer choice: the paper reports the best layer chosen on the CV test folds. Here: nested
    selection (inner grouped CV on the training folds only) and the last layer.
(2) Selectivity: a surface baseline that sees only the text -- TF-IDF character 1-4-grams and word
    unigrams+bigrams with logistic regression, under the same grouped CV (CMCS by word pair, ICB by
    identity group). If surface n-grams already separate the classes, the probe result says little.
Writes out/probe_controls.json.
Paths (env, optional): RP_DATA_DIR (CMCS probe_dataset.json; default data/), RP_OUT_DIR (emb_*.npz in,
probe_controls.json out; default out/), ICB_FP2_DIR (ICB probe_dataset.json + emb; default ../fp_icb/fp2/out)."""
import json, os, sys
import numpy as np
from probe1 import word_groups as P1W
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from config import DATA_DIR, OUT_DIR as OUT, ICB_FP2_DIR as FP2
sys.path.insert(0, os.path.join(HERE, "..", "fp_icb"))
from icb_eval import EXT_LANGS  # noqa: E402  languages each external classifier's model card names
# external probes use only the languages the head is scored in (as cmcs_external.py)
EXT_HUB = {"ext_uhhlt-Amharic-HSD": "uhhlt/amharic-hate-speech",
           "ext_TiRoBERTa-abuse": "fgaim/tiroberta-abusiveness-detection",
           "ext_textdetox-glot500": "textdetox/glot500-toxicity-classifier",
           "ext_textdetox-xlmr-large": "textdetox/xlmr-large-toxicity-classifier-v2",
           "ext_mmBERT-multiling": "GhadeerALbadani/mmbert-Multilingual_detection_of_hate_speech"}
SEEDS = [42, 1, 7]
CMCS = {"AfroXLMR-Social": "afroxlmr-social", "Glot500": "glot500-base", "AfroXLMR-base": "afro-xlmr-base",
        "AfriBERTa": "afriberta_large", "XLM-R base": "xlm-roberta-base", "AfroXLMR-large": "afro-xlmr-large",
        "mBERT": "bert-base-multilingual-cased", "textdetox XLMR-large": "ext_textdetox-xlmr-large",
        "mmBERT multiling.": "ext_mmBERT-multiling", "textdetox Glot500": "ext_textdetox-glot500",
        "uhhlt Amharic": "ext_uhhlt-Amharic-HSD", "TiRoBERTa abuse": "ext_TiRoBERTa-abuse"}


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def folds(y, g, seed, k=5):
    return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, g)


def oof(Xl, y, g, seed):
    p = np.zeros(len(y))
    for tr, te in folds(y, g, seed):
        m = lr().fit(Xl[tr], y[tr]); p[te] = m.predict_proba(Xl[te])[:, 1]
    return p


def summary(y, p):
    return {"acc": round(float(((p >= .5) == y).mean()), 4), "bal_acc": round(balanced_accuracy_score(y, p >= .5), 4),
            "auc": round(roc_auc_score(y, p), 4)}


def best_layer(X, y, g):
    """paper's procedure: best layer by OOF accuracy on the test folds (seed 42)."""
    accs = [((oof(X[:, L], y, g, 42) >= .5) == y).mean() for L in range(X.shape[1])]
    return int(np.argmax(accs)), float(max(accs))


def nested(X, y, g, seed):
    p = np.zeros(len(y)); chosen = []
    for tr, te in folds(y, g, seed):
        sc = []
        for L in range(X.shape[1]):
            pi = np.zeros(len(tr))
            for itr, ite in folds(y[tr], g[tr], seed + 1, k=4):
                pi[ite] = lr().fit(X[tr][itr, L], y[tr][itr]).predict_proba(X[tr][ite, L])[:, 1]
            sc.append(roc_auc_score(y[tr], pi))
        L = int(np.argmax(sc)); chosen.append(L)
        p[te] = lr().fit(X[tr, L], y[tr]).predict_proba(X[te, L])[:, 1]
    return p, chosen


def bow(texts, y, g):
    res = {}
    for name, vec in {"char1-4": lambda: TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), min_df=2, sublinear_tf=True),
                      "word1-2": lambda: TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True)}.items():
        P = []
        for s in SEEDS:
            p = np.zeros(len(y))
            for tr, te in folds(y, g, s):
                v = vec(); Xtr = v.fit_transform(texts[tr])
                m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(Xtr, y[tr])
                p[te] = m.predict_proba(v.transform(texts[te]))[:, 1]
            P.append(p)
        res[name] = summary(y, np.mean(P, 0))
    return res


def main():
    out = {}
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    texts = np.array([e["sentence"] for e in ex]); y = np.array([e["label"] for e in ex])
    g = P1W([e["pair_id"] for e in ex])
    lang = np.array([e["language"] for e in ex])
    out["cmcs_bow"] = bow(texts, y, g); print("CMCS BoW", out["cmcs_bow"], flush=True)
    icb = json.load(open(os.path.join(FP2, "probe_dataset.json"), encoding="utf-8"))
    ti = np.array([e["text"] for e in icb]); yi = np.array([int(e["label"]) if not isinstance(e["label"], str) else int(e["label"] != "benign") for e in icb])
    gi = np.array([e["identity"] for e in icb])
    out["icb_bow"] = bow(ti, yi, gi); print("ICB BoW", out["icb_bow"], flush=True)
    out["cmcs_probe"] = {}
    for name, slug in CMCS.items():
        d = np.load(os.path.join(OUT, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        X, yy, gg = d["X"], d["labels"].astype(int), P1W(d["pair_ids"])
        assert (yy == y).all()
        if slug in EXT_HUB:
            keep = np.isin(lang, EXT_LANGS[EXT_HUB[slug]])
            X, yy, gg = X[keep], yy[keep], gg[keep]
        bL, bacc = best_layer(X, yy, gg)
        P, ch = [], []
        for s in SEEDS:
            p, c = nested(X, yy, gg, s); P.append(p); ch.append(c)
        last = np.mean([oof(X[:, -1], yy, gg, s) for s in SEEDS], 0)
        out["cmcs_probe"][name] = {"best_layer": bL, "best_acc_testfold_selected": round(bacc, 4),
                                   "nested": summary(yy, np.mean(P, 0)), "nested_layers": ch,
                                   "last_layer": summary(yy, last), "n_probe": int(len(yy)), "slug": slug}
        print(name, out["cmcs_probe"][name], flush=True)
        json.dump(out, open(os.path.join(OUT, "probe_controls.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
