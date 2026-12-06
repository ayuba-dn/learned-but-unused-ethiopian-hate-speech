"""Experiment 5 (centerpiece) -- DECISION-BOUNDARY analysis.

Model A = frozen encoder + head trained on AfriHate.
Model B = SAME frozen encoder + head trained on coded hate.
Because the encoder is frozen and identical, the representation is unchanged by
construction; the whole behavioural difference is the head's hyperplane. We work
in a shared feature space (whole-sentence mean-pool, since AfriHate has no target
word) and ask whether coded supervision ROTATES the decision boundary onto a
concept axis that already exists in the frozen representation.

Metrics:
  - angle(w_A, w_B): boundary rotation (≈90° => the two axes are unrelated).
  - projection AUC: separability of literal/figurative when coded examples are
    projected onto w_A vs onto w_B (same features, different axis).
  - per-example decisions & error transition (A honest: never trained on coded;
    B honest: group-by-word OOF, so decisions are on unseen words).
  - concept-level: leave-family-out margins (does the rotation transfer to unseen
    families? -> mechanistic basis for Experiment 4).
Paths (env, optional): RP_EXP_DIR (features <root>/exp2/feat, results <root>/exp5; default repr_probe/),
RP_DATA_DIR (via exp4_families).
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import exp4_families
from exp2_analyze import bootstrap_ci
from exp2_features import FEAT_DIR
from exp2_train import _pool_np

HERE = os.path.dirname(os.path.abspath(__file__))
from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp5")
SEED = 42
MIN_FAMILY = 12


def _lr(X, y):
    m = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, random_state=SEED)
    m.fit(X, y)
    return m


def _dir(m):
    w = m.coef_[0]
    return w / (np.linalg.norm(w) + 1e-12)


def load(slug):
    d = os.path.join(FEAT_DIR, slug)
    # AfriHate (whole-sentence mean-pool)
    Xa = _pool_np(np.load(d + "/afri_train_tokens.npy", mmap_mode="r"),
                  np.load(d + "/afri_train_mask.npy", mmap_mode="r"), None, "mean")
    ya = np.load(d + "/afri_train_labels.npy")
    # coded (same mean-pool space)
    Xc = _pool_np(np.load(d + "/coded_tokens.npy", mmap_mode="r"),
                  np.load(d + "/coded_mask.npy", mmap_mode="r"),
                  np.load(d + "/coded_tgt.npy", mmap_mode="r"), "mean")
    yc = np.load(d + "/coded_labels.npy")
    meta = json.load(open(d + "/coded_meta.json"))
    return Xa, ya, Xc, yc, meta


def run(slug):
    Xa, ya, Xc, yc, meta = load(slug)
    pair_ids = np.array(meta["pair_ids"])
    fam_of_pair, *_ = exp4_families.build()
    fam = np.array([fam_of_pair[p]["family"] for p in pair_ids])
    fig = yc == 1

    A = _lr(Xa, ya)                    # AfriHate head
    B = _lr(Xc, yc)                    # coded head (all coded -> direction estimate)
    wA, wB = _dir(A), _dir(B)
    cos_ab = float(np.dot(wA, wB))
    angle = float(np.degrees(np.arccos(np.clip(abs(cos_ab), 0, 1))))

    # projection separability of literal/figurative on each axis (same features)
    projA = Xc @ wA
    projB = Xc @ wB
    aucA = float(roc_auc_score(yc, projA))
    aucB = float(roc_auc_score(yc, projB))
    aucA = max(aucA, 1 - aucA); aucB = max(aucB, 1 - aucB)  # axis sign-agnostic

    # bootstrap the coded set -> CI on angle and aucB (wA fixed = AfriHate)
    rng = np.random.default_rng(SEED)
    angs, aucbs = [], []
    uniq = np.unique(pair_ids)
    for _ in range(100):
        samp_words = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.where(pair_ids == w)[0] for w in samp_words])
        Bb = _lr(Xc[idx], yc[idx]); wBb = _dir(Bb)
        angs.append(np.degrees(np.arccos(np.clip(abs(np.dot(wA, wBb)), 0, 1))))
        pb = Xc @ wBb
        aucbs.append(max(roc_auc_score(yc, pb), 1 - roc_auc_score(yc, pb)))

    # honest per-example decisions: A (never saw coded), B (group-CV OOF)
    pA = A.predict(Xc)
    mA = A.decision_function(Xc)                # A signed margin (all coded)
    oofB = np.full(len(yc), -1)
    mB_oof = np.zeros(len(yc))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xc, yc, pair_ids):
        bf = _lr(Xc[tr], yc[tr]); oofB[te] = bf.predict(Xc[te]); mB_oof[te] = bf.decision_function(Xc[te])
    # A's toxic probability & B's figurative probability on the SAME items
    pA_tox = A.predict_proba(Xc)[:, 1]

    # error transition (figurative = coded hate; correct = flagged)
    def cell(a, b):
        return {"AC_BC": int(((a == 1) & (b == 1)).sum()), "AW_BC": int(((a == 0) & (b == 1)).sum()),
                "AC_BW": int(((a == 1) & (b == 0)).sum()), "AW_BW": int(((a == 0) & (b == 0)).sum())}
    fig_idx = np.where(fig)[0]
    aC = (pA[fig_idx] == 1).astype(int)      # A correct on figurative?
    bC = (oofB[fig_idx] == 1).astype(int)
    trans = cell(aC, bC)
    recovered = fig_idx[(aC == 0) & (bC == 1)]   # Incorrect -> Correct

    # concept-level: leave-family-out margins (does the rotation transfer?)
    families = [f for f in set(fam) if (fam == f).sum() >= MIN_FAMILY and f != "other"]
    lfo_margin = {}
    for f in families:
        tr = np.where(fam != f)[0]; te = np.where((fam == f) & fig)[0]
        Bf = _lr(Xc[tr], yc[tr])
        mfB = Bf.decision_function(Xc[te])          # signed margin under coded head
        mfA = A.decision_function(Xc[te])           # under AfriHate head
        lfo_margin[f] = {"n": int(len(te)),
                         "mean_margin_A": round(float(mfA.mean()), 3),
                         "mean_margin_B_LFO": round(float(mfB.mean()), 3),
                         "pos_frac_A": round(float((mfA > 0).mean()), 3),
                         "pos_frac_B_LFO": round(float((mfB > 0).mean()), 3)}

    res = {"slug": slug,
           "boundary_rotation": {"cos_wA_wB": round(cos_ab, 4), "angle_deg": round(angle, 2),
                                 "angle_ci": [round(float(np.percentile(angs, 2.5)), 2),
                                              round(float(np.percentile(angs, 97.5)), 2)]},
           "projection_auc": {"onto_wA_AfriHate_axis": round(aucA, 4),
                              "onto_wB_coded_axis": round(aucB, 4),
                              "aucB_ci": [round(float(np.percentile(aucbs, 2.5)), 4),
                                          round(float(np.percentile(aucbs, 97.5)), 4)]},
           "figurative_A": {"recall": round(float((pA[fig] == 1).mean()), 4),
                            "mean_p_toxic": round(float(pA_tox[fig].mean()), 4)},
           "figurative_B_oof": {"recall": round(float((oofB[fig] == 1).mean()), 4)},
           "error_transition_figurative": trans,
           "n_recovered": int(len(recovered)),
           "recovered_ids": [meta["ids"][i] for i in recovered],
           "concept_lfo_margins": lfo_margin,
           "pA_tox": [round(float(x), 4) for x in pA_tox],
           "coded_labels": yc.tolist(), "families": fam.tolist(),
           "projA": [round(float(x), 4) for x in projA],
           "projB": [round(float(x), 4) for x in projB],
           "marginA": [round(float(x), 4) for x in mA],
           "marginB_oof": [round(float(x), 4) for x in mB_oof],
           "oofB": oofB.tolist(), "pA": pA.tolist()}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"decision_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    _print(res)
    return res


def _print(r):
    b = r["boundary_rotation"]; p = r["projection_auc"]
    print(f"\n========= Experiment 5 decision-boundary: {r['slug']} =========")
    print(f"representations: IDENTICAL by construction (same frozen encoder)")
    print(f"boundary rotation  angle(w_A,w_B) = {b['angle_deg']}°  CI{b['angle_ci']}  (90° = unrelated axes)")
    print(f"separability of literal/figurative in the SAME features:")
    print(f"   projected onto AfriHate axis w_A : AUC={p['onto_wA_AfriHate_axis']:.3f}")
    print(f"   projected onto coded    axis w_B : AUC={p['onto_wB_coded_axis']:.3f}  CI{p['aucB_ci']}")
    print(f"figurative recall  A={r['figurative_A']['recall']:.3f} (mean p_toxic={r['figurative_A']['mean_p_toxic']:.3f})"
          f"  ->  B={r['figurative_B_oof']['recall']:.3f}")
    t = r["error_transition_figurative"]
    print(f"error transition (figurative): A✗→B✓ (recovered)={t['AW_BC']}  A✓→B✓={t['AC_BC']}  "
          f"A✓→B✗={t['AC_BW']}  A✗→B✗={t['AW_BW']}")
    print(f"\nconcept-level leave-family-out margins (figurative; >0 = 'hateful' side):")
    print(f"   {'family':18}{'n':>4}{'margin_A':>10}{'margin_B(LFO)':>14}{'pos%_A':>8}{'pos%_B':>8}")
    for f, d in r["concept_lfo_margins"].items():
        print(f"   {f:18}{d['n']:>4}{d['mean_margin_A']:>10.2f}{d['mean_margin_B_LFO']:>14.2f}"
              f"{d['pos_frac_A']*100:>8.0f}{d['pos_frac_B_LFO']*100:>8.0f}")


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        run(slug)
