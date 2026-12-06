"""FP2 -- extract frozen contextual embeddings for every ICB sentence, all
layers, three poolings (CLS, mean-pool, target-identity-token), for each of the
12 deployed HSD encoders (ours + external). Encoders stay FROZEN. Caches to
fp2/out/emb_<slug>_<strategy>.npz.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "repr_probe")))
from extract import get_extractor  # frozen Extractor (all layers, poolings)

OUT = os.path.join(HERE, "fp2", "out")
CKPT = os.path.abspath(os.path.join(HERE, "..", "encoder_pilot", "afrihate_ft_binary"))

# slug -> (path, type). Ours = our AfriHate fine-tunes; external = public HSD.
ENCODERS = {
    "mBERT": (os.path.join(CKPT, "bert-base-multilingual-cased"), "ours"),
    "XLM-R-base": (os.path.join(CKPT, "xlm-roberta-base"), "ours"),
    "Glot500": (os.path.join(CKPT, "glot500-base"), "ours"),
    "AfriBERTa": (os.path.join(CKPT, "afriberta_large"), "ours"),
    "AfroXLMR-base": (os.path.join(CKPT, "afro-xlmr-base"), "ours"),
    "AfroXLMR-large": (os.path.join(CKPT, "afro-xlmr-large"), "ours"),
    "AfroXLMR-Social": (os.path.join(CKPT, "AfroXLMR-Social"), "ours"),
    "uhhlt-Amharic-HSD": ("uhhlt/amharic-hate-speech", "external"),
    "TiRoBERTa-abuse": ("fgaim/tiroberta-abusiveness-detection", "external"),
    "textdetox-glot500": ("textdetox/glot500-toxicity-classifier", "external"),
    "textdetox-xlmr-large": ("textdetox/xlmr-large-toxicity-classifier-v2", "external"),
    "mmBERT-multiling": ("GhadeerALbadani/mmbert-Multilingual_detection_of_hate_speech", "external"),
}
STRATEGIES = ("target_mean", "cls", "mean_pool")


def load_ds():
    return json.load(open(os.path.join(OUT, "probe_dataset.json"), encoding="utf-8"))


def build(slug):
    path, mtype = ENCODERS[slug]
    done = all(os.path.exists(os.path.join(OUT, f"emb_{slug}_{s}.npz")) for s in STRATEGIES)
    if done:
        return
    ex = load_ds()
    extr = get_extractor(path, with_head=True)  # probe the encoder body of the HSD model
    vecs = {s: [] for s in STRATEGIES}
    tgt_ok = []
    for i, e in enumerate(ex):
        r = extr.representations(e["text"], e.get("char_start"), e.get("char_end"), strategies=STRATEGIES)
        for s in STRATEGIES:
            vecs[s].append(r[s])
        tgt_ok.append(float(r.get("_target_ok", [1.0])[0]))
        if i % 400 == 0:
            print(f"    {slug} {i}/{len(ex)}", flush=True)
    meta = dict(ids=np.array([e["id"] for e in ex]),
                labels=np.array([e["label"] for e in ex]),
                identity=np.array([e["identity"] for e in ex]),
                language=np.array([e["language"] for e in ex]),
                target_ok=np.array(tgt_ok, dtype=np.float32))
    for s in STRATEGIES:
        np.savez_compressed(os.path.join(OUT, f"emb_{slug}_{s}.npz"),
                            X=np.stack(vecs[s]).astype(np.float32), **meta)
    print(f"  {slug}: cached {np.stack(vecs[STRATEGIES[0]]).shape} tgt_ok={np.mean(tgt_ok):.2f}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1:] or list(ENCODERS)
    for slug in which:
        try:
            build(slug)
        except Exception as e:
            print(f"  FAIL {slug}: {str(e)[:120]}", flush=True)
