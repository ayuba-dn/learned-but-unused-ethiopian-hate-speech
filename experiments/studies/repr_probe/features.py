"""Compute & cache frozen target-word embeddings for every example, all layers."""
import os
import numpy as np

from config import OUT_DIR, downstream_path
from extract import get_extractor


def compute_embeddings(slug, examples, strategy="target_mean", cache=True,
                       model_path=None, with_head=True):
    """Return dict with X [n, n_layers, hid], plus aligned metadata arrays.

    Caches to out/emb_<slug>_<strategy>.npz. The encoder is frozen throughout.
    model_path overrides the default fine-tuned-checkpoint location (used for the
    CPT ladder, which probes raw MLM encoders with with_head=False).
    """
    cpath = os.path.join(OUT_DIR, f"emb_{slug}_{strategy}.npz")
    if cache and os.path.exists(cpath):
        d = np.load(cpath, allow_pickle=True)
        return {k: d[k] for k in d.files}

    ex = get_extractor(model_path or downstream_path(slug), with_head=with_head)
    vecs, tgt_ok = [], []
    for e in examples:
        r = ex.representations(
            e["sentence"], e.get("char_start"), e.get("char_end"),
            strategies=(strategy,),
        )
        vecs.append(r[strategy])                      # [n_layers, hid]
        tgt_ok.append(float(r.get("_target_ok", [1.0])[0]) if strategy == "target_mean" else 1.0)

    X = np.stack(vecs, axis=0)                        # [n, n_layers, hid]
    out = {
        "X": X.astype(np.float32),
        "ids": np.array([e["id"] for e in examples]),
        "labels": np.array([e["label"] for e in examples]),
        "pair_ids": np.array([e["pair_id"] for e in examples]),
        "langs": np.array([e["language"] for e in examples]),
        "target_ok": np.array(tgt_ok, dtype=np.float32),
    }
    if cache:
        np.savez_compressed(cpath, **out)
    return out
