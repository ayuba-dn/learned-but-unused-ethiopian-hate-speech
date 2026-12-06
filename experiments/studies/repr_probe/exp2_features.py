"""Experiment 2 -- frozen-feature extraction.

We FREEZE the raw pretrained encoder (the representation Experiment 1
characterised) and cache its last-hidden-layer token embeddings for:
  - AfriHate binary train/test (pooled am+ti+or; {abuse,hate}->1, normal->0)
  - the coded minimal-pair benchmark (with target-word wordpiece masks)

All classification heads in Experiment 2 train on these cached features, so the
encoder is provably never updated and the ONLY variable is the head.

Cache layout: exp2/feat/<slug>/<split>_{tokens.npy(fp16),mask.npy,labels.npy,meta.json}
tokens: [N, L, H]  mask: [N, L] bool  (coded also gets tgt.npy [N,L] bool)
Paths (env, optional): RP_DATA_DIR (probe_dataset.json; default data/), RP_EXP_DIR (feature cache at
<root>/exp2/feat; default repr_probe/). NB build() overwrites; feature cache is keyed by slug only.
"""
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR, EXP_DIR
AFRI_CACHE = os.path.abspath(os.path.join(HERE, "..", "encoder_pilot", "afrihate_cache"))
FEAT_DIR = os.path.join(EXP_DIR, "exp2", "feat")
LANGS = {"amharic": "amh", "tigrinya": "tir", "oromo": "orm"}
MAXLEN = 96


def _binarize(labels):
    return [1 if v in (1, 2) else 0 for v in labels]


def load_afrihate(split):
    texts, labels, langs = [], [], []
    for lang, cfg in LANGS.items():
        d = json.load(open(os.path.join(AFRI_CACHE, f"{cfg}_{split}.json")))
        texts += d["text"]
        labels += _binarize(d["label"])
        langs += [lang] * len(d["label"])
    return texts, labels, langs


def load_coded():
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    return ex


@torch.no_grad()
def _extract(tok, enc_model, texts, spans=None, device="cpu"):
    """Return tokens [N,L,H] fp16, mask [N,L] bool, tgt [N,L] bool (if spans)."""
    N = len(texts)
    H = enc_model.config.hidden_size
    tokens = np.zeros((N, MAXLEN, H), dtype=np.float16)
    mask = np.zeros((N, MAXLEN), dtype=bool)
    tgt = np.zeros((N, MAXLEN), dtype=bool) if spans is not None else None
    B = 32
    for i in range(0, N, B):
        batch = texts[i:i + B]
        kw = dict(truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="pt")
        if spans is not None:
            enc = tok(batch, return_offsets_mapping=True, **kw)
            offs = enc.pop("offset_mapping")
        else:
            enc = tok(batch, **kw)
        model_in = {k: v.to(device) for k, v in enc.items()}
        hs = enc_model(**model_in).last_hidden_state  # [B,L,H]
        tokens[i:i + B] = hs.cpu().numpy().astype(np.float16)
        mask[i:i + B] = model_in["attention_mask"].bool().cpu().numpy()
        if spans is not None:
            for j in range(len(batch)):
                cs, ce = spans[i + j]
                if cs is None:
                    continue
                for k, (a, b) in enumerate(offs[j].tolist()):
                    if a == b:
                        continue
                    if a < ce and b > cs:
                        tgt[i + j, k] = True
        if (i // B) % 20 == 0:
            print(f"    {i}/{N}", flush=True)
    return tokens, mask, tgt


def build(slug, model_path, device=None):
    from transformers import AutoModel, AutoTokenizer

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    out = os.path.join(FEAT_DIR, slug)
    os.makedirs(out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_path)
    enc_model = AutoModel.from_pretrained(model_path).to(device).eval()
    for p in enc_model.parameters():
        p.requires_grad_(False)

    # ---- AfriHate ----
    for split in ["train", "test"]:
        texts, labels, langs = load_afrihate(split)
        print(f"  afrihate {split}: {len(texts)}")
        tokens, mask, _ = _extract(tok, enc_model, texts, device=device)
        np.save(os.path.join(out, f"afri_{split}_tokens.npy"), tokens)
        np.save(os.path.join(out, f"afri_{split}_mask.npy"), mask)
        np.save(os.path.join(out, f"afri_{split}_labels.npy"), np.array(labels))
        json.dump({"langs": langs}, open(os.path.join(out, f"afri_{split}_meta.json"), "w"))
        del tokens, mask

    # ---- coded pairs ----
    coded = load_coded()
    spans = [(e.get("char_start"), e.get("char_end")) for e in coded]
    print(f"  coded: {len(coded)}")
    tokens, mask, tgt = _extract(tok, enc_model, [e["sentence"] for e in coded],
                                 spans=spans, device=device)
    np.save(os.path.join(out, "coded_tokens.npy"), tokens)
    np.save(os.path.join(out, "coded_mask.npy"), mask)
    np.save(os.path.join(out, "coded_tgt.npy"), tgt)
    np.save(os.path.join(out, "coded_labels.npy"), np.array([e["label"] for e in coded]))
    json.dump({
        "ids": [e["id"] for e in coded],
        "pair_ids": [e["pair_id"] for e in coded],
        "langs": [e["language"] for e in coded],
        "label_names": [e["label_name"] for e in coded],
        "target_words": [e["target_word"] for e in coded],
        "tgt_ok": [bool(tgt[i].any()) for i in range(len(coded))],
    }, open(os.path.join(out, "coded_meta.json"), "w"))
    print(f"  tgt-mask coverage: {np.mean([tgt[i].any() for i in range(len(coded))]):.2f}")
    print("  wrote", out)


if __name__ == "__main__":
    import sys
    reg = {
        "afro-xlmr-base": "Davlan/afro-xlmr-base",
        "AfroXLMR-Social": "Tadesse/AfroXLMR-Social",
    }
    which = sys.argv[1:] or ["afro-xlmr-base"]
    for slug in which:
        print(f"=== {slug} ===")
        build(slug, reg[slug])
