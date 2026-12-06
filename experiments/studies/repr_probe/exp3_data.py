"""Experiment 3 -- data: AfriHate (HSD supervision) + coded pairs (context
supervision), with a WORD-LEVEL split of the coded set.

The coded words are split into:
  - coded_train : words whose contextual labels are used as auxiliary supervision.
  - coded_test  : words HELD OUT entirely -- used only to (a) re-probe the trained
                  encoder and (b) evaluate coded-hate detection. This prevents the
                  auxiliary task from contaminating either measurement and makes the
                  coded-hate evaluation a genuine test of generalisation to UNSEEN
                  culturally-coded words.
Paths (env, optional): RP_DATA_DIR (probe_dataset.json; default data/).
"""
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
from config import DATA_DIR
AFRI_CACHE = os.path.abspath(os.path.join(HERE, "..", "encoder_pilot", "afrihate_cache"))
LANGS = {"amharic": "amh", "tigrinya": "tir", "oromo": "orm"}


def load_afrihate(split):
    texts, labels = [], []
    for cfg in LANGS.values():
        d = json.load(open(os.path.join(AFRI_CACHE, f"{cfg}_{split}.json")))
        texts += d["text"]
        labels += [1 if v in (1, 2) else 0 for v in d["label"]]
    return texts, labels


def load_coded():
    return json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))


def coded_word_split(test_frac=0.4, seed=42):
    """Split by pair_id (word). Returns (train_pairs, test_pairs, examples)."""
    ex = load_coded()
    pair_lang = {}
    for e in ex:
        pair_lang.setdefault(e["pair_id"], e["language"])
    pairs = sorted(pair_lang)
    langs = [pair_lang[p] for p in pairs]
    # stratify by language where possible (oromo is tiny -> fall back)
    try:
        tr, te = train_test_split(pairs, test_size=test_frac, stratify=langs, random_state=seed)
    except ValueError:
        tr, te = train_test_split(pairs, test_size=test_frac, random_state=seed)
    return set(tr), set(te), ex


def split_examples(ex, pair_set):
    return [e for e in ex if e["pair_id"] in pair_set]


if __name__ == "__main__":
    from collections import Counter
    tr, te, ex = coded_word_split()
    tre = split_examples(ex, tr)
    tee = split_examples(ex, te)
    print(f"coded words: train={len(tr)} test={len(te)}")
    print(f"coded sentences: train={len(tre)} test={len(tee)}")
    print("train lang:", Counter(e["language"] for e in tre))
    print("test  lang:", Counter(e["language"] for e in tee))
    at, al = load_afrihate("train")
    print(f"afrihate train={len(at)} toxic_frac={np.mean(al):.2f}")
