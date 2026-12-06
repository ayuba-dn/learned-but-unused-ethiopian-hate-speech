"""Experiment 4 -- does direct coded-hate supervision learn a general concept or
lexical/family memorisation?

Reuses the Experiment-2 setup (frozen encoder + simple coded-trained head on cached
features). Three evaluation protocols on the coded benchmark:

  LWO  leave-word-out   : group-by-word CV (a word's sentences never split).
                          The word's FAMILY is still represented in training.
  LFO  leave-family-out : train on all families except F, test on F (F is NOVEL).
  XLING cross-language leave-concept-out : hold out one (concept,language) instance;
                          the SAME concept in OTHER languages stays in training
                          (tests concept transfer across languages).

Gap = LWO(family) - LFO(family): large gap => family/lexical memorisation;
small gap => the concept transfers to unseen families.
Paths (env, optional): RP_EXP_DIR (features <root>/exp2/feat, Exp2 reference <root>/exp2/results_<slug>.json,
results to <root>/exp4; default repr_probe/), RP_DATA_DIR (via exp4_families).
"""
import json
import os
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import exp4_families
from exp2_features import FEAT_DIR
from exp2_train import _pool_np

HERE = os.path.dirname(os.path.abspath(__file__))
from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp4")
SEED = 42
MIN_FAMILY = 12  # families smaller than this are not held out as LFO targets


def _clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))


def load(slug, pooling="target_mean"):
    d = os.path.join(FEAT_DIR, slug)
    tok = np.load(os.path.join(d, "coded_tokens.npy"), mmap_mode="r")
    mask = np.load(os.path.join(d, "coded_mask.npy"), mmap_mode="r")
    tgt = np.load(os.path.join(d, "coded_tgt.npy"), mmap_mode="r")
    y = np.load(os.path.join(d, "coded_labels.npy"))
    meta = json.load(open(os.path.join(d, "coded_meta.json")))
    X = _pool_np(tok, mask, tgt, pooling)
    return X, y, meta


def _metrics(y, p):
    fig = y == 1
    fn = int((fig & (p == 0)).sum())
    return {"acc": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 4),
            "precision_fig": round(precision_score(y, p, pos_label=1, zero_division=0), 4),
            "recall_fig": round(recall_score(y, p, pos_label=1, zero_division=0), 4),
            "fn": fn, "fnr": round(fn / max(1, int(fig.sum())), 4), "n": int(len(y))}


def run(slug, pooling="target_mean"):
    X, y, meta = load(slug, pooling)
    pair_ids = np.array(meta["pair_ids"])
    langs = np.array(meta["langs"])
    fam_of_pair, by_id, xling, concept_pairs = exp4_families.build()
    fam = np.array([fam_of_pair[p]["family"] for p in pair_ids])
    concept = np.array([exp4_families.re.sub(r"[^a-z]", "",
                        (fam_of_pair[p]["meaning"] or "").lower().split("/")[0]) for p in pair_ids])
    res = {"slug": slug, "pooling": pooling, "n": len(y),
           "family_counts": {f: int((fam == f).sum()) for f in set(fam)}}

    # ---- LWO: group-by-word CV -> OOF preds ----
    oof = np.full(len(y), -1)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, te in skf.split(X, y, pair_ids):
        m = _clf(); m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
    res["LWO"] = {"overall": _metrics(y, oof),
                  "pred": oof.tolist(),
                  "by_family": {f: _metrics(y[fam == f], oof[fam == f]) for f in set(fam)}}

    # ---- LFO: leave-family-out ----
    lfo_pred = np.full(len(y), -1)
    families = [f for f in set(fam) if (fam == f).sum() >= MIN_FAMILY and f != "other"]
    for f in families:
        tr = np.where(fam != f)[0]; te = np.where(fam == f)[0]
        m = _clf(); m.fit(X[tr], y[tr]); lfo_pred[te] = m.predict(X[te])
    covered = lfo_pred >= 0
    res["LFO"] = {"families_heldout": families,
                  "overall": _metrics(y[covered], lfo_pred[covered]),
                  "pred": lfo_pred.tolist(),
                  "by_family": {f: _metrics(y[fam == f], lfo_pred[fam == f]) for f in families}}

    # ---- gap per family: LWO(family) - LFO(family) ----
    res["gap_by_family"] = {}
    for f in families:
        lwo_a = res["LWO"]["by_family"][f]["acc"]
        lfo_a = res["LFO"]["by_family"][f]["acc"]
        res["gap_by_family"][f] = {"lwo_acc": lwo_a, "lfo_acc": lfo_a,
                                   "gap": round(lwo_a - lfo_a, 4),
                                   "lwo_recall": res["LWO"]["by_family"][f]["recall_fig"],
                                   "lfo_recall": res["LFO"]["by_family"][f]["recall_fig"]}

    # ---- XLING: cross-language leave-concept-out ----
    # concept present in >=2 langs: hold out one language's instance, keep others in train.
    xkeys = [k for k in xling]
    xl_present, xl_novel = [], []  # (y_true, pred) for figurative held-out instances
    for k in xkeys:
        pids = concept_pairs[k]
        inst_langs = defaultdict(list)
        for pid in pids:
            inst_langs[fam_of_pair[pid]["language"]].append(pid)
        for lg, pidlist in inst_langs.items():
            te = np.where(np.isin(pair_ids, pidlist))[0]
            if len(te) == 0:
                continue
            # (a) concept seen in OTHER languages (leave-one-language-out for this concept)
            tr = np.where(~np.isin(pair_ids, pidlist))[0]
            m = _clf(); m.fit(X[tr], y[tr]); pa = m.predict(X[te])
            # (b) concept fully novel (remove ALL languages of this concept)
            trn = np.where(~np.isin(pair_ids, pids))[0]
            mn = _clf(); mn.fit(X[trn], y[trn]); pn = mn.predict(X[te])
            for i, idx in enumerate(te):
                if y[idx] == 1:  # figurative = coded hate
                    xl_present.append((1, int(pa[i])))
                    xl_novel.append((1, int(pn[i])))
    def _acc(pairs):
        return round(float(np.mean([p == t for t, p in pairs])), 4) if pairs else None
    res["XLING"] = {"n_fig_instances": len(xl_present),
                    "concept_seen_other_lang_recall": _acc(xl_present),
                    "concept_fully_novel_recall": _acc(xl_novel),
                    "concepts": xkeys}

    # ---- AfriHate-trained head reference (from Exp2), per family ----
    e2 = os.path.join(EXP_DIR, "exp2", f"results_{slug}.json")
    if os.path.exists(e2):
        d = json.load(open(e2))
        base = np.array(d["heads"]["baseline"]["coded"]["pred"])
        res["afrihate_head"] = {"overall": _metrics(y, base),
                                "by_family": {f: _metrics(y[fam == f], base[fam == f]) for f in set(fam)}}

    # ---- representation analysis: within vs across family cosine (figurative target vectors) ----
    figX = X[y == 1]; figfam = fam[y == 1]
    Xn = figX / (np.linalg.norm(figX, axis=1, keepdims=True) + 1e-9)
    S = Xn @ Xn.T
    within, across = [], []
    for i in range(len(figfam)):
        for j in range(i + 1, len(figfam)):
            (within if figfam[i] == figfam[j] else across).append(S[i, j])
    res["repr_similarity"] = {"within_family_mean": round(float(np.mean(within)), 4),
                              "across_family_mean": round(float(np.mean(across)), 4)}
    # failure geometry: for LFO figurative, max cosine to any SEEN (other-family) figurative
    seen_ok, seen_bad = [], []
    for f in families:
        te = np.where((fam == f) & (y == 1))[0]
        seenmask = (fam != f) & (y == 1)
        Xs = X[seenmask]; Xsn = Xs / (np.linalg.norm(Xs, axis=1, keepdims=True) + 1e-9)
        for idx in te:
            v = X[idx] / (np.linalg.norm(X[idx]) + 1e-9)
            msim = float((Xsn @ v).max())
            (seen_ok if lfo_pred[idx] == 1 else seen_bad).append(msim)
    res["failure_geometry"] = {
        "lfo_correct_max_sim_to_seen": round(float(np.mean(seen_ok)), 4) if seen_ok else None,
        "lfo_missed_max_sim_to_seen": round(float(np.mean(seen_bad)), 4) if seen_bad else None}

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"results_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    return res


def _print(r):
    print(f"\n============ Experiment 4: {r['slug']} ({r['pooling']}) ============")
    print(f"families: {r['family_counts']}")
    print(f"\nLWO (leave-word-out, family present): acc={r['LWO']['overall']['acc']:.3f} "
          f"recall_fig={r['LWO']['overall']['recall_fig']:.3f} FNR={r['LWO']['overall']['fnr']:.3f}")
    print(f"LFO (leave-family-out, family NOVEL): acc={r['LFO']['overall']['acc']:.3f} "
          f"recall_fig={r['LFO']['overall']['recall_fig']:.3f} FNR={r['LFO']['overall']['fnr']:.3f}")
    print(f"\n{'family':18}{'n':>4}{'LWO acc':>9}{'LFO acc':>9}{'gap':>7}{'LWO rec':>9}{'LFO rec':>9}")
    for f, g in sorted(r["gap_by_family"].items(), key=lambda kv: -kv[1]["gap"]):
        n = r["family_counts"][f]
        print(f"{f:18}{n:>4}{g['lwo_acc']:>9.3f}{g['lfo_acc']:>9.3f}{g['gap']:>+7.3f}"
              f"{g['lwo_recall']:>9.3f}{g['lfo_recall']:>9.3f}")
    x = r["XLING"]
    print(f"\nXLING cross-language leave-concept-out ({x['n_fig_instances']} figurative instances):")
    print(f"   concept seen in OTHER language: recall={x['concept_seen_other_lang_recall']}")
    print(f"   concept FULLY novel          : recall={x['concept_fully_novel_recall']}")
    rs = r["repr_similarity"]; fg = r["failure_geometry"]
    print(f"\nrepr cosine: within-family={rs['within_family_mean']:.3f}  across-family={rs['across_family_mean']:.3f}")
    print(f"LFO figurative max-sim-to-seen:  correct={fg['lfo_correct_max_sim_to_seen']}  "
          f"missed={fg['lfo_missed_max_sim_to_seen']}")
    if "afrihate_head" in r:
        print(f"\n[ref] AfriHate-trained head overall coded acc={r['afrihate_head']['overall']['acc']:.3f}")


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        _print(run(slug))
