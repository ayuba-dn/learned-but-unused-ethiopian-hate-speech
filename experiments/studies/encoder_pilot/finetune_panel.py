# -*- coding: utf-8 -*-
"""Fine-tune the in-house classifiers on AfriHate (Amharic, Tigrinya and Afaan Oromoo).

Every base encoder gets the same recipe: pooled AfriHate train, per-language evaluation. The default
task is binary (toxic = hate or abusive); --three-class keeps the original three labels.

Resumable: per-model results go to finetune_panel_binary.json (binary) or finetune_panel.json
(three-class), checkpoints to afrihate_ft_binary/<slug>/ or afrihate_ft/<slug>/; finished models are skipped.

Run:  python finetune_panel.py               # binary (default)
      python finetune_panel.py --three-class
"""
import io
import json
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import requests
import torch
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "finetune_panel.json")
CKPT_DIR = os.path.join(HERE, "afrihate_ft")
DS = "mteb/AfriHateClassification"
LANGS = {"amharic": "amh", "tigrinya": "tir", "oromo": "orm"}
MAXLEN = 128

# Binary is the DEFAULT: our annotator data is binary (Toxic = Hate ∪ Abuse). AfriHate's
# 3-class {0 normal, 1 abuse, 2 hate} collapses deterministically {1,2}->toxic, {0}->not,
# which is the exact same positive class the annotators label. Pass --three-class to train
# and report the original 3-way instead. Binary results write to finetune_panel_binary.json.
BINARY = True
NUM_LABELS = 2

# Ordered low→high Ethiopian/African exposure (+ social). Fast/important first.
MODELS = [
    "Davlan/afro-xlmr-base",       # African-adapted (primary)
    "castorini/afriberta_large",   # trained on am+ti+om explicitly (small, fast)
    "FacebookAI/xlm-roberta-base", # weak Ethiopian — LOW anchor
    "cis-lmu/glot500-base",        # broad coverage — MID
    "bert-base-multilingual-cased",# weak — LOW anchor
    "Tadesse/AfroXLMR-Social",     # social-adapted — the CPT base
    "Davlan/afro-xlmr-large",      # SIZE-REFERENCE (large) — direct ~0.78 comparison
    # --- EthioLLM family + AfroLM (knows-vs-uses deployed-head extension, 2026-10) ---
    "EthioNLP/EthioLLM-s-70k",     # 139M
    "EthioNLP/EthioLLM-b-250K",    # 278M
    "EthioNLP/EthioLLM-l-250K",    # 550M (large — instability guard below)
    "bonadossou/afrolm_active_learning",  # AfroLM 264M
]

# afro-xlmr-large collapsed (all-one-class, recall=1.0) at BOTH 2e-5 and 1e-5 —
# classic XLM-R-large fine-tuning instability. Fix: much lower LR + longer warmup
# + more epochs to compensate for the smaller steps. (AfroXLMR-Social, also large,
# trained fine at 2e-5 — so this is per-model, not a size law.)
LR = {"Davlan/afro-xlmr-large": 5e-6, "EthioNLP/EthioLLM-l-250K": 5e-6}
WARMUP = {"Davlan/afro-xlmr-large": 0.1, "EthioNLP/EthioLLM-l-250K": 0.1}
EPOCHS = {"Davlan/afro-xlmr-large": 5, "EthioNLP/EthioLLM-l-250K": 5}
DEFAULT_LR = 2e-5
DEFAULT_WARMUP = 0.06
DEFAULT_EPOCHS = 3


DATA_CACHE = os.path.join(HERE, "afrihate_cache")


def _hf_headers():
    tok = (os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
           or os.environ.get("HUGGING_FACE_HUB_TOKEN"))
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _get(url, params=None, tries=5):
    """Authenticated GET with retries + backoff — unauthenticated HF requests get
    throttled and read-time-out; a token gives higher rate limits + faster CDN."""
    import time
    for a in range(tries):
        try:
            r = requests.get(url, params=params, headers=_hf_headers(), timeout=300)
            r.raise_for_status()
            return r
        except Exception as e:
            if a == tries - 1:
                raise
            wait = 5 * (a + 1)
            print(f"   fetch retry {a + 1}/{tries} after {type(e).__name__}; sleeping {wait}s", flush=True)
            time.sleep(wait)


def load_split(cfg, split):
    """Load AfriHate (text, labels). Cached locally after first download so reruns
    never hit the HF CDN again."""
    os.makedirs(DATA_CACHE, exist_ok=True)
    cf = os.path.join(DATA_CACHE, f"{cfg}_{split}.json")
    if os.path.exists(cf):
        d = json.load(open(cf))
        return d["text"], d["label"]
    files = _get(
        "https://datasets-server.huggingface.co/parquet", params={"dataset": DS}
    ).json()["parquet_files"]
    urls = [f["url"] for f in files if f["config"] == cfg and f["split"] == split]
    df = pd.concat(pd.read_parquet(io.BytesIO(_get(u).content)) for u in urls)
    text = df["text"].astype(str).tolist()
    label = [int(v) for v in df["label"].tolist()]
    json.dump({"text": text, "label": label}, open(cf, "w"), ensure_ascii=False)
    return text, label


class DSet(torch.utils.data.Dataset):
    def __init__(self, enc, labels):
        self.enc, self.labels = enc, labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[i])
        return item


def run_model(base, train, tests):
    tok = AutoTokenizer.from_pretrained(base)
    enc = tok(train[0], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
    model = AutoModelForSequenceClassification.from_pretrained(base, num_labels=NUM_LABELS)
    args = TrainingArguments(
        output_dir=os.path.join(CKPT_DIR, "_ckpt"),
        num_train_epochs=EPOCHS.get(base, DEFAULT_EPOCHS), per_device_train_batch_size=16,
        learning_rate=LR.get(base, DEFAULT_LR), warmup_ratio=WARMUP.get(base, DEFAULT_WARMUP),
        weight_decay=0.01, logging_steps=100, save_strategy="no", report_to=[],
        fp16=False, dataloader_pin_memory=False, disable_tqdm=True,
    )
    Trainer(model=model, args=args, train_dataset=DSet(enc, train[1])).train()

    model.eval()
    dev = model.device
    res, macro = {}, []
    for lang, (te, gold) in tests.items():
        preds = []
        for i in range(0, len(te), 64):
            b = tok(te[i : i + 64], truncation=True, max_length=MAXLEN, padding=True,
                    return_tensors="pt").to(dev)
            with torch.no_grad():
                preds += model(**b).logits.argmax(-1).cpu().tolist()
        if BINARY:
            # gold/preds are already 0/1 (labels collapsed in main). Report the toxic
            # (positive) class F1/P/R plus 2-class macro-F1 — proper for imbalanced binary.
            f1p = f1_score(gold, preds, pos_label=1, zero_division=0)
            res[lang] = {"toxic_F1": round(f1p, 3),
                         "toxic_P": round(precision_score(gold, preds, pos_label=1, zero_division=0), 3),
                         "toxic_R": round(recall_score(gold, preds, pos_label=1, zero_division=0), 3),
                         "macro_f1": round(f1_score(gold, preds, average="macro"), 3),
                         "n_test": len(gold), "n_toxic": int(sum(gold)), "F1": round(f1p, 3)}
            macro.append(f1p)
        else:
            m3 = f1_score(gold, preds, average="macro")
            gb = [1 if v in (1, 2) else 0 for v in gold]
            pb = [1 if v in (1, 2) else 0 for v in preds]
            res[lang] = {"macro_f1_3class": round(m3, 3), "binary_F1": round(f1_score(gb, pb), 3),
                         "binary_P": round(precision_score(gb, pb, zero_division=0), 3),
                         "binary_R": round(recall_score(gb, pb, zero_division=0), 3),
                         "F1": round(f1_score(gb, pb), 3)}
            macro.append(m3)
    res["_avg"] = round(float(np.mean(macro)), 3)
    slug = base.split("/")[-1]
    save = os.path.join(CKPT_DIR, slug)
    os.makedirs(save, exist_ok=True)
    model.save_pretrained(save)
    tok.save_pretrained(save)
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--three-class", action="store_true",
                    help="train/report the original 3-way AfriHate task (default: binary toxic).")
    args = ap.parse_args()
    global BINARY, NUM_LABELS, CACHE, CKPT_DIR
    BINARY = not args.three_class
    NUM_LABELS = 2 if BINARY else 3
    CACHE = os.path.join(HERE, "finetune_panel_binary.json" if BINARY else "finetune_panel.json")
    CKPT_DIR = os.path.join(HERE, "afrihate_ft_binary" if BINARY else "afrihate_ft")
    print(f"mode: {'BINARY (toxic = hate∪abuse)' if BINARY else '3-class'} | cache -> {os.path.basename(CACHE)}",
          flush=True)

    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    train = ([], [])
    for cfg in LANGS.values():
        t, y = load_split(cfg, "train")
        train[0].extend(t)
        train[1].extend(y)
    tests = {lang: load_split(cfg, "test") for lang, cfg in LANGS.items()}
    if BINARY:  # collapse {1 abuse, 2 hate} -> 1 toxic, {0 normal} -> 0
        binz = lambda ys: [1 if v in (1, 2) else 0 for v in ys]
        train = (train[0], binz(train[1]))
        tests = {lang: (te, binz(gold)) for lang, (te, gold) in tests.items()}
    print(f"train {len(train[0])} (am+ti+om) | test {sum(len(v[0]) for v in tests.values())}", flush=True)

    for base in MODELS:
        if cache.get(base, {}).get("done"):
            print(f"·· cached {base}")
            continue
        print(f"\n>> fine-tuning {base}", flush=True)
        try:
            r = run_model(base, train, tests)
            r["done"] = True
        except Exception as e:
            r = {"error": str(e)[:160], "done": True}
            print(f"   FAILED: {str(e)[:140]}", flush=True)
        cache[base] = r
        json.dump(cache, open(CACHE, "w"), ensure_ascii=False, indent=2)
        if "error" not in r:
            print(f"   avg={r['_avg']}  | am/ti/om F1 = "
                  f"{r['amharic']['F1']}/{r['tigrinya']['F1']}/{r['oromo']['F1']}", flush=True)

    metric = "toxic F1" if BINARY else "3-class macro-F1"
    print("\n" + "=" * 78)
    print(f"{'base model':34}{'avg':>8}{'am F1':>8}{'ti F1':>8}{'om F1':>8}  ({metric})")
    print("=" * 78)
    for base in MODELS:
        r = cache.get(base, {})
        if "error" in r or not r.get("done"):
            print(f"{base.split('/')[-1][:33]:34}{'FAILED':>8}")
            continue
        print(f"{base.split('/')[-1][:33]:34}{r['_avg']:>8.2f}"
              f"{r['amharic']['F1']:>8.2f}{r['tigrinya']['F1']:>8.2f}{r['oromo']['F1']:>8.2f}")
    print(f"\navg = mean {metric} across am/ti/om; per-lang columns = toxic (positive-class) F1.")


if __name__ == "__main__":
    main()
