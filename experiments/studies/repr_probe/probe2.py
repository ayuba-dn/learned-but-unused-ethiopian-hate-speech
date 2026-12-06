"""Probe 2 -- the EXISTING downstream HSD classifier (fine-tuned AfriHate binary).

We do NOT retrain. We run the frozen classifier on the same sentences and record
predicted class, confidence, and correctness. The downstream binary label aligns
with our contextual label: figurative(1) should be flagged toxic(1); literal(0)
should be not-toxic(0). So Probe-2 'correct' = downstream pred == contextual
label -- i.e. does the deployed classifier separate the two senses of the word?
"""
import numpy as np

from config import downstream_path
from extract import get_extractor


def run_downstream(slug, examples):
    ex = get_extractor(downstream_path(slug))
    hate = ex.hate_index()  # == 1 for these checkpoints
    sents = [e["sentence"] for e in examples]
    preds, confs, probs = ex.classify(sents)
    probs = np.array(probs)
    rows = []
    for e, p, c, pr in zip(examples, preds, confs, probs):
        flagged = int(p == hate)                 # predicted toxic?
        rows.append({
            "id": e["id"],
            "label": e["label"],                 # 1=figurative(should flag), 0=literal
            "pred_flagged": flagged,
            "correct": int(flagged == e["label"]),
            "confidence": round(float(c), 4),
            "p_toxic": round(float(pr[hate]), 4),
        })
    acc = float(np.mean([r["correct"] for r in rows]))
    return rows, acc
