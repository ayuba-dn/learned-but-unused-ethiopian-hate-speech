""" reference angles for the Exp5 boundary rotation, and a held-out
projection AUC. In 768-1024 dims unrelated directions are near 90 deg, so ~85 deg between the AfriHate
head (w_A) and the coded head (w_B) means little without references:
  - A-A': AfriHate heads fitted on two disjoint halves of AfriHate train (5 random splits)
  - B-B': coded heads fitted on two disjoint halves of CMCS word pairs (5 random splits)
  - A-random: w_A vs random Gaussian directions
Held-out projection AUC: CMCS items projected onto a w_B fitted on the other word-pair folds.
Writes exp5/reference_<slug>.json.
Paths (env, optional): RP_EXP_DIR (<root>/exp2/feat in, <root>/exp5 out; via exp5_decision), RP_DATA_DIR."""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from exp5_decision import load, _lr, _dir, OUT, SEED


def ang(u, v):
    return float(np.degrees(np.arccos(np.clip(abs(np.dot(u, v)), 0, 1))))


def run(slug):
    Xa, ya, Xc, yc, meta = load(slug)
    pid = np.array(meta["pair_ids"])
    rng = np.random.default_rng(SEED)
    wA, wB = _dir(_lr(Xa, ya)), _dir(_lr(Xc, yc))
    aa, bb = [], []
    for _ in range(5):
        idx = rng.permutation(len(ya)); h = len(ya) // 2
        aa.append(ang(_dir(_lr(Xa[idx[:h]], ya[idx[:h]])), _dir(_lr(Xa[idx[h:]], ya[idx[h:]]))))
        u = rng.permutation(np.unique(pid)); half = set(u[:len(u) // 2].tolist())
        m = np.array([p in half for p in pid])
        bb.append(ang(_dir(_lr(Xc[m], yc[m])), _dir(_lr(Xc[~m], yc[~m]))))
    rnd = [ang(wA, r / np.linalg.norm(r)) for r in rng.standard_normal((200, Xa.shape[1]))]
    proj = np.zeros(len(yc))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(Xc, yc, pid):
        proj[te] = Xc[te] @ _dir(_lr(Xc[tr], yc[tr]))
    projA = Xc @ wA
    auc = lambda p: max(roc_auc_score(yc, p), 1 - roc_auc_score(yc, p))
    res = {"slug": slug, "angle_A_B": round(ang(wA, wB), 2),
           "angle_A_Ahalf": [round(x, 2) for x in aa], "angle_B_Bhalf": [round(x, 2) for x in bb],
           "angle_A_random_mean_min": [round(float(np.mean(rnd)), 2), round(float(np.min(rnd)), 2)],
           "proj_auc_B_heldout": round(float(auc(proj)), 4),
           "proj_auc_B_insample": round(float(auc(Xc @ wB)), 4), "proj_auc_A": round(float(auc(projA)), 4)}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"reference_{slug}.json"), "w"), indent=1)
    print(res, flush=True)


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        run(s)
