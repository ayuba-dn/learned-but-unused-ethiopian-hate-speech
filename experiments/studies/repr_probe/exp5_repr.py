"""Experiment 5 -- representation-change analysis (supporting).

The decision-boundary result uses a FROZEN encoder, so representations are
identical by construction. This module addresses the natural follow-up: when the
encoder IS fine-tuned (as in deployment), how much does the representation
actually change? We compare the raw pretrained encoder vs the AfriHate-fine-tuned
encoder, per layer, on the coded examples, using linear CKA and mean cosine
similarity. High similarity => even end-to-end fine-tuning leaves the
representation largely intact, so the behavioural change is concentrated in the
head/decision boundary (consistent with Outcome A and with Experiment 3).
Paths (env, optional): RP_OUT_DIR (emb_*_target_mean.npz from run.py/run_roster.py; default repr_probe/out),
RP_EXP_DIR (results to <root>/exp5; default repr_probe/).
"""
import json
import os

import numpy as np

from config import EXP_DIR, OUT_DIR
OUT = os.path.join(EXP_DIR, "exp5")
EMB = OUT_DIR
PAIRS = {  # slug -> (raw npz, fine-tuned npz)
    "afro-xlmr-base": ("emb_afroxlmr-base_target_mean", "emb_afro-xlmr-base_target_mean"),
    "AfroXLMR-Social": ("emb_afroxlmr-social_target_mean", "emb_AfroXLMR-Social_target_mean"),
}


def linear_cka(X, Y):
    X = X - X.mean(0, keepdims=True)
    Y = Y - Y.mean(0, keepdims=True)
    hsic = np.linalg.norm(Y.T @ X, ord="fro") ** 2
    nx = np.linalg.norm(X.T @ X, ord="fro")
    ny = np.linalg.norm(Y.T @ Y, ord="fro")
    return float(hsic / (nx * ny + 1e-12))


def run(slug):
    raw = np.load(os.path.join(EMB, PAIRS[slug][0] + ".npz"))["X"]      # [N, L, H]
    ft = np.load(os.path.join(EMB, PAIRS[slug][1] + ".npz"))["X"]
    L = raw.shape[1]
    layers = []
    for l in range(L):
        Xr, Xf = raw[:, l, :], ft[:, l, :]
        cka = linear_cka(Xr, Xf)
        # per-example cosine (row-wise), mean
        cr = Xr / (np.linalg.norm(Xr, axis=1, keepdims=True) + 1e-9)
        cf = Xf / (np.linalg.norm(Xf, axis=1, keepdims=True) + 1e-9)
        cos = float((cr * cf).sum(1).mean())
        layers.append({"layer": l, "cka": round(cka, 4), "mean_cosine": round(cos, 4)})
    res = {"slug": slug, "n_layers": L, "layers": layers,
           "final_layer_cka": layers[-1]["cka"],
           "min_cka": min(x["cka"] for x in layers),
           "min_cka_layer": min(layers, key=lambda x: x["cka"])["layer"]}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"repr_{slug}.json"), "w"), indent=1)
    print(f"\n=== representation change (raw vs AfriHate-fine-tuned): {slug} ===")
    print(f"{'layer':>6}{'CKA':>8}{'cosine':>9}")
    for x in layers:
        print(f"{x['layer']:>6}{x['cka']:>8.3f}{x['mean_cosine']:>9.3f}")
    print(f"min CKA={res['min_cka']:.3f} @ layer {res['min_cka_layer']}; final-layer CKA={res['final_layer_cka']:.3f}")
    return res


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        run(slug)
