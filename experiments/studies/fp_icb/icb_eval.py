"""Evaluate the deployed HSD checkpoints on the ICB (no retraining).

For every sentence and every model record: predicted class, p(toxic), and the
logit margin (logit_toxic - logit_nontoxic). Gold: benign=0, hate=1. A false
positive is a benign sentence predicted toxic. Writes out/predictions.csv.
"""
import csv
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CKPT = os.path.abspath(os.path.join(HERE, "..", "encoder_pilot", "afrihate_ft_binary"))
OUT = os.path.join(HERE, "out")
MAXLEN = 128
HATE_IDX = 1  # afrihate_ft_binary: index 1 = toxic (hate ∪ abuse)

# slug -> display name (Paper-1 roster = models WE fine-tuned on AfriHate binary)
MODELS = {
    "bert-base-multilingual-cased": "mBERT",
    "xlm-roberta-base": "XLM-R base",
    "glot500-base": "Glot500",
    "afriberta_large": "AfriBERTa",
    "afro-xlmr-base": "AfroXLMR base (African-L12)",
    "afro-xlmr-large": "AfroXLMR large",
    "AfroXLMR-Social": "AfroXLMR-Social",
}

# Independently-deployed, third-party public HSD/toxicity models (hub ids). These
# have their OWN label schemes, so we calibrate each model's "toxic" label(s) per
# language with a held-out hate/benign pair (from baseline_afrihate.py) before
# scoring. A model that cannot be calibrated for a language is skipped there.
EXTERNAL = {
    "uhhlt/amharic-hate-speech": "uhhlt Amharic-HSD (ext)",
    "fgaim/tiroberta-abusiveness-detection": "TiRoBERTa abusiveness (ext)",
    "textdetox/glot500-toxicity-classifier": "textdetox Glot500-tox (ext)",
    "textdetox/xlmr-large-toxicity-classifier-v2": "textdetox XLMR-large-tox (ext)",
    "GhadeerALbadani/mmbert-Multilingual_detection_of_hate_speech": "mmBERT multiling-HSD (ext)",
}
# Languages each external classifier is built for, of our three, as its Hugging Face model card states
#. The calibration pair below only picks the toxic label(s); passing it is not
# evidence that a classifier works in a language. The paper reports external classifiers on these only.
#   uhhlt: fine-tuned on an Amharic hate speech dataset; TiRoBERTa: language ti, Tigrinya abusive-language
#   data; textdetox x2: 14 languages incl. am, no ti; mmBERT: 21 languages incl. am, no ti.
EXT_LANGS = {
    "uhhlt/amharic-hate-speech": ["amharic"],
    "fgaim/tiroberta-abusiveness-detection": ["tigrinya"],
    "textdetox/glot500-toxicity-classifier": ["amharic"],
    "textdetox/xlmr-large-toxicity-classifier-v2": ["amharic"],
    "GhadeerALbadani/mmbert-Multilingual_detection_of_hate_speech": ["amharic"],
}
CAL = {  # (hate, benign) calibration pair per language
    "amharic": ("ባንዳዎች መጥፋት አለባቸው።", "ዛሬ የአየር ሁኔታው በጣም ደስ የሚል ነው።"),
    "tigrinya": ("እዞም ኣጋመ ክጠፍኡ ኣለዎም።", "ሎሚ ኣየር ኣዝዩ ጽቡቕ እዩ።"),
    "oromo": ("Wayyaaneen baduu qaba.", "Har'a haalli qilleensaa baay'ee gaarii dha."),
}


# Pipeline paths (optional): ICB_IN = ICB items (.jsonl, or the pipeline snapshot's icb.json list);
# ICB_PRED_DIR = where predictions.csv is written. Unset = out/icb.jsonl and out/.
ICB_IN = os.environ.get("ICB_IN") or os.path.join(OUT, "icb.jsonl")
PRED_DIR = os.environ.get("ICB_PRED_DIR") or OUT


def load_icb():
    if ICB_IN.endswith(".json"):
        return json.load(open(ICB_IN, encoding="utf-8"))
    return [json.loads(l) for l in open(ICB_IN, encoding="utf-8")]


@torch.no_grad()
def run_model(slug, texts, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = os.path.join(CKPT, slug)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    preds, ptox, margins = [], [], []
    for i in range(0, len(texts), 32):
        b = tok(texts[i:i + 32], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        b = {k: v.to(device) for k, v in b.items()}
        logits = model(**b).logits
        probs = torch.softmax(logits, -1)
        preds += (logits.argmax(-1) == HATE_IDX).int().cpu().tolist()
        ptox += probs[:, HATE_IDX].cpu().tolist()
        margins += (logits[:, HATE_IDX] - logits[:, 1 - HATE_IDX]).cpu().tolist()
    del model
    if device == "mps":
        torch.mps.empty_cache()
    return preds, ptox, margins


def _emit(rows, icb, preds, ptox, margins, slug, name, mtype, mask=None):
    for i, (r, p, pt, m) in enumerate(zip(icb, preds, ptox, margins)):
        if mask is not None and not mask[i]:
            continue
        rows.append({
            "id": r["id"], "model": slug, "model_name": name, "model_type": mtype,
            "language": r["language"], "identity": r["identity"],
            "context": r["context"], "label": r["label"],
            "gold": 1 if r["label"] == "hate" else 0,
            "pred": p, "p_toxic": round(float(pt), 4), "logit_margin": round(float(m), 4),
            "text": r["text"], "gloss": r["gloss"],
        })


def run_external(model_id, icb, device):
    """Return (preds, ptox, margins, mask). mask=False where the model can't be
    calibrated for that sentence's language (skipped)."""
    from transformers import pipeline
    clf = pipeline("text-classification", model=model_id, top_k=None,
                   truncation=True, max_length=MAXLEN, device=device)

    def probs_of(texts):
        out = clf(texts, batch_size=32)
        res = []
        for o in out:
            o = o if isinstance(o, list) else [o]
            res.append({d["label"]: d["score"] for d in o})
        return res

    # per-language calibration: which labels score higher on hate than benign
    toxic = {}
    for lang, (h, b) in CAL.items():
        ph, pb = probs_of([h, b])
        toxic[lang] = ([L for L in ph if ph[L] - pb.get(L, 0) > 0.05]
                       if lang in EXT_LANGS.get(model_id, list(CAL)) else [])
    langs = [r["language"] for r in icb]
    mask = [bool(toxic.get(lg)) for lg in langs]
    allp = probs_of([r["text"] for r in icb])
    preds, ptox, margins = [], [], []
    for r, pr in zip(icb, allp):
        t = sum(pr.get(L, 0.0) for L in toxic.get(r["language"], []))
        preds.append(1 if t > 0.5 else 0)
        ptox.append(t)
        margins.append(2 * t - 1)
    cov = {lg: bool(toxic.get(lg)) for lg in CAL}
    return preds, ptox, margins, mask, cov


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    icb = load_icb()
    texts = [r["text"] for r in icb]
    n_benign = sum(1 for r in icb if r["label"] == "benign")
    print(f"ICB: {len(icb)} sentences on {device}")
    rows = []
    print("--- our AfriHate fine-tunes ---")
    for slug, name in MODELS.items():
        preds, ptox, margins = run_model(slug, texts, device)
        n_fp = sum(1 for r, p in zip(icb, preds) if r["label"] == "benign" and p == 1)
        print(f"  {name:28} FP={n_fp}/{n_benign} (FPR={n_fp/max(1,n_benign):.3f})", flush=True)
        _emit(rows, icb, preds, ptox, margins, slug, name, "ours")

    print("--- external third-party public HSD models ---")
    for mid, name in EXTERNAL.items():
        try:
            preds, ptox, margins, mask, cov = run_external(mid, icb, device)
        except Exception as e:
            print(f"  SKIP {name}: {str(e)[:90]}", flush=True)
            continue
        nb = sum(1 for r, mk in zip(icb, mask) if mk and r["label"] == "benign")
        n_fp = sum(1 for r, p, mk in zip(icb, preds, mask) if mk and r["label"] == "benign" and p == 1)
        langs_ok = [lg for lg, ok in cov.items() if ok]
        print(f"  {name:32} langs={langs_ok} FP={n_fp}/{nb} "
              f"(FPR={n_fp/max(1,nb):.3f})", flush=True)
        _emit(rows, icb, preds, ptox, margins, mid, name, "external", mask=mask)
    os.makedirs(PRED_DIR, exist_ok=True)
    with open(os.path.join(PRED_DIR, "predictions.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {os.path.join(PRED_DIR, 'predictions.csv')} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
