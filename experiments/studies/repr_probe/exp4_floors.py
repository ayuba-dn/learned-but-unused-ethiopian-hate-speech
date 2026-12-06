"""Experiment 4 -- robustness floors that bound the 'not memorisation' claim.

1) LEXICAL / STATIC floor: probe the target word's LAYER-0 (context-free) embedding.
   Because literal and figurative use the SAME word, a context-free representation
   cannot separate the two senses -> near chance. If the real (last-layer)
   contextual model is far above this floor, the signal is contextual, not lexical.

2) LABEL-PERMUTATION floor: shuffle the labels and re-run leave-family-out N times.
   Establishes the chance level for the LFO split; the real LFO accuracy must sit
   well above it (empirical p-value reported).
Paths (env, optional): RP_DATA_DIR (probe_dataset.json), RP_EXP_DIR (features <root>/exp2/feat; floors JSON
and the layer0_<slug>.npy cache in <root>/exp4; default repr_probe/). NB layer0 cache is keyed by slug only:
reuse an RP_EXP_DIR only for the same CMCS version.
"""
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import exp4_families
from exp2_features import FEAT_DIR
from exp2_train import _pool_np

HERE = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR, EXP_DIR
OUT = os.path.join(EXP_DIR, "exp4")
SEED = 42
ENC = {"afro-xlmr-base": "Davlan/afro-xlmr-base", "AfroXLMR-Social": "Tadesse/AfroXLMR-Social"}
MIN_FAMILY = 12
N_PERM = int(os.environ.get("N_PERM", 50))  # N_PERM=2000 for finer p-values


def _clf():
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED))


@torch.no_grad()
def layer0_features(slug):
    """Target-word mean of the LAYER-0 (embedding) hidden state -- context-free."""
    cache = os.path.join(OUT, f"layer0_{slug}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    from transformers import AutoModel, AutoTokenizer
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(ENC[slug])
    model = AutoModel.from_pretrained(ENC[slug], output_hidden_states=True).eval()  # CPU
    feats = []
    for i in range(0, len(ex), 32):
        batch = ex[i:i + 32]
        enc = tok([e["sentence"] for e in batch], truncation=True, max_length=96,
                  padding="max_length", return_offsets_mapping=True, return_tensors="pt")
        offs = enc.pop("offset_mapping")
        h0 = model(**enc).hidden_states[0]  # [B,L,H] layer-0
        for j, e in enumerate(batch):
            cs, ce = e.get("char_start"), e.get("char_end")
            idx = [k for k, (a, b) in enumerate(offs[j].tolist()) if a != b and a < (ce or 0) and b > (cs or 0)]
            v = h0[j, idx].mean(0) if idx else h0[j].mean(0)
            feats.append(v.numpy())
    X = np.stack(feats).astype(np.float32)
    os.makedirs(OUT, exist_ok=True)
    np.save(cache, X)
    return X


def lwo_lfo_acc(X, y, pair_ids, fam, families):
    # LWO
    oof = np.full(len(y), -1)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, pair_ids):
        m = _clf(); m.fit(X[tr], y[tr]); oof[te] = m.predict(X[te])
    lwo = float((oof == y).mean())
    # LFO
    lfo_pred = np.full(len(y), -1)
    for f in families:
        tr = np.where(fam != f)[0]; te = np.where(fam == f)[0]
        m = _clf(); m.fit(X[tr], y[tr]); lfo_pred[te] = m.predict(X[te])
    cov = lfo_pred >= 0
    return round(lwo, 4), round(float((lfo_pred[cov] == y[cov]).mean()), 4)


def run(slug, n_perm=N_PERM):
    tok = np.load(os.path.join(FEAT_DIR, slug, "coded_tokens.npy"), mmap_mode="r")
    mask = np.load(os.path.join(FEAT_DIR, slug, "coded_mask.npy"), mmap_mode="r")
    tgt = np.load(os.path.join(FEAT_DIR, slug, "coded_tgt.npy"), mmap_mode="r")
    y = np.load(os.path.join(FEAT_DIR, slug, "coded_labels.npy"))
    meta = json.load(open(os.path.join(FEAT_DIR, slug, "coded_meta.json")))
    X = _pool_np(tok, mask, tgt, "target_mean")            # real (last-layer, contextual)
    pair_ids = np.array(meta["pair_ids"])
    fam_of_pair, *_ = exp4_families.build()
    fam = np.array([fam_of_pair[p]["family"] for p in pair_ids])
    families = [f for f in set(fam) if (fam == f).sum() >= MIN_FAMILY and f != "other"]

    real_lwo, real_lfo = lwo_lfo_acc(X, y, pair_ids, fam, families)

    # 1) lexical/static floor
    X0 = layer0_features(slug)
    lex_lwo, lex_lfo = lwo_lfo_acc(X0, y, pair_ids, fam, families)

    # 2) label-permutation floor (LFO on shuffled labels)
    rng = np.random.default_rng(SEED)
    perm_lfo = []
    for _ in range(n_perm):
        yp = rng.permutation(y)
        _, lf = lwo_lfo_acc(X, yp, pair_ids, fam, families)
        perm_lfo.append(lf)
    perm_lfo = np.array(perm_lfo)
    emp_p = float((np.sum(perm_lfo >= real_lfo) + 1) / (n_perm + 1))

    out = {"slug": slug, "real_lwo": real_lwo, "real_lfo": real_lfo,
           "lexical_floor": {"lwo": lex_lwo, "lfo": lex_lfo},
           "permutation_floor": {"mean": round(float(perm_lfo.mean()), 4),
                                 "std": round(float(perm_lfo.std()), 4),
                                 "max": round(float(perm_lfo.max()), 4),
                                 "empirical_p_vs_real_lfo": round(emp_p, 4), "n_perm": n_perm}}
    json.dump(out, open(os.path.join(OUT, f"floors_{slug}.json" if n_perm == 50 else f"floors_{slug}_p{n_perm}.json"), "w"), indent=1)
    print(f"\n=== floors: {slug} ===")
    print(f"  REAL (contextual):   LWO={real_lwo:.3f}  LFO={real_lfo:.3f}")
    print(f"  LEXICAL floor (layer-0, context-free): LWO={lex_lwo:.3f}  LFO={lex_lfo:.3f}")
    print(f"  PERMUTATION floor (LFO, shuffled labels): {perm_lfo.mean():.3f}±{perm_lfo.std():.3f} "
          f"(max {perm_lfo.max():.3f})  empirical p={emp_p:.4f}")
    return out


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base", "AfroXLMR-Social"]):
        run(slug)
