"""Train heads on the frozen deployed body and score every text.

Heads, all MLP-256 on mean-pooled features (the paper's joint fix, Appendix):
  B  : AfriHate train only
  Bp : AfriHate train + 7,680 duplicated AfriHate rows (volume control for R)
  R  : AfriHate train + CMCS x30 (the joint fix)
  Rs : AfriHate train + CMCS x30 with CMCS labels shuffled (same texts, no coded signal)
D is the deployed head's own P(toxic). Five seeds; the score per head is the
seed-mean probability. Thresholds: per language, the 90th percentile of the
score on AfriHate-test benign items (10% FPR; 5% and 20% kept for sensitivity),
fixed before any real-data scoring. Pre-election texts (texts_pre.parquet) are
scored with the same heads and thresholds when their features exist.
Also reports R's CMCS accuracy under grouped-by-word 5-fold CV (no leakage).
Usage: python heads.py <slug>   -> enc/<slug>/{scores.parquet, heads.json}
Paths (env, optional; see es_paths.py): ES_OUT_DIR (texts*.parquet, enc/<slug>/), RP_DATA_DIR (CMCS
probe_dataset.json; must be the one texts.parquet was built from -- checked by uid).
"""
import json, os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import es_paths
K, SEEDS, FPR = 30, range(5), 0.10
CMCS = es_paths.CMCS


def mlp(seed):
    return MLPClassifier(hidden_layer_sizes=(256,), max_iter=300, random_state=seed, early_stopping=True)


def main(slug):
    enc = es_paths.out("enc", slug)
    d = pd.read_parquet(es_paths.out("texts.parquet"))
    X = np.load(os.path.join(enc, "feats.npy")).astype(np.float32)
    d["D"] = np.load(os.path.join(enc, "ptox.npy"))
    if os.path.exists(os.path.join(enc, "feats_pre.npy")):
        pre = pd.read_parquet(es_paths.out("texts_pre.parquet"))
        pre["D"] = np.load(os.path.join(enc, "ptox_pre.npy"))
        X = np.vstack([X, np.load(os.path.join(enc, "feats_pre.npy")).astype(np.float32)])
        d = pd.concat([d, pre], ignore_index=True)
    tr = (d.set == "afri_train").values
    cm = (d.set == "cmcs").values
    sc = StandardScaler().fit(X[tr])
    X = sc.transform(X)
    Xtr, ytr = X[tr], d.gold.values[tr]
    Xc, yc = X[cm], d.gold.values[cm]
    ex = json.load(open(CMCS)); es_paths.check_cmcs_alignment(d[cm], ex)
    words = np.array([e["target_word"] for e in ex])

    rng = np.random.default_rng(0)
    dup = rng.choice(len(ytr), size=K * len(yc), replace=True)
    train = {
        "B": (Xtr, ytr),
        "Bp": (np.vstack([Xtr, Xtr[dup]]), np.concatenate([ytr, ytr[dup]])),
        "R": (np.vstack([Xtr] + [Xc] * K), np.concatenate([ytr] + [yc] * K)),
        "Rs": (np.vstack([Xtr] + [Xc] * K), np.concatenate([ytr] + [rng.permutation(yc)] * K)),
    }
    info = {"slug": slug}
    for h, (Xh, yh) in train.items():
        P = np.stack([mlp(s).fit(Xh, yh).predict_proba(X)[:, 1] for s in SEEDS])
        d[h] = P.mean(0)
        d[f"{h}_sd"] = P.std(0)
        print(f"[{slug}] head {h} trained", flush=True)

    # R's coded accuracy without leakage (CMCS held out by target word)
    accs = {"B": [], "R": []}
    for tri, tei in GroupKFold(5).split(Xc, yc, groups=words):
        accs["B"].append(accuracy_score(yc[tei], mlp(0).fit(Xtr, ytr).predict(Xc[tei])))
        Xj = np.vstack([Xtr] + [Xc[tri]] * K)
        yj = np.concatenate([ytr] + [yc[tri]] * K)
        accs["R"].append(accuracy_score(yc[tei], mlp(0).fit(Xj, yj).predict(Xc[tei])))
    accs["D"] = [accuracy_score(yc, d.D.values[cm] > 0.5)]
    info["cmcs_acc_cv"] = {h: round(float(np.mean(v)), 3) for h, v in accs.items()}

    # matched-FPR thresholds from AfriHate-test benign, per language
    te = d[d.set == "afri_test"]
    info["thr"], info["afri_test_auc"] = {}, {}
    for h in ("D", "B", "Bp", "R", "Rs"):
        info["afri_test_auc"][h] = round(float(roc_auc_score(te.gold, te[h])), 3)
        for fpr, tag in ((FPR, ""), (0.05, "_f05"), (0.20, "_f20")):
            t = {lg: float(np.quantile(g.loc[g.gold == 0, h], 1 - fpr)) for lg, g in te.groupby("lang")}
            info["thr"][h + tag] = t
            d[f"{h}_pred{tag}"] = (d[h] >= d.lang.map(t)).astype(int)
        d[f"{h}_pred05"] = (d[h] >= 0.5).astype(int)
    d.drop(columns=["text"]).to_parquet(os.path.join(enc, "scores.parquet"), index=False)
    json.dump(info, open(os.path.join(enc, "heads.json"), "w"), indent=2)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
