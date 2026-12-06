"""Compare Probe 1 (linear recoverability) vs Probe 2 (downstream classifier) and
produce the 4-cell error analysis.

4 cells per example (Probe1 correct? x Probe2 correct?):
  A  probe_ok & clf_ok     -> encoder encodes it AND classifier uses it
  B  probe_ok & clf_bad    -> info is linearly present but the HEAD doesn't use it (bottleneck = head)
  C  probe_bad & clf_bad   -> representation limitation (neither recovers it)
  D  probe_bad & clf_ok    -> classifier right w/o linear signal in target word -> lexical/dataset cue
"""
import numpy as np

CELL = {(1, 1): "A_both", (1, 0): "B_head_bottleneck",
        (0, 0): "C_repr_limit", (0, 1): "D_lexical_cue"}


def interpret_cell(best_layer_acc, downstream_acc, thresh=0.70):
    hi_p1 = best_layer_acc >= thresh
    hi_p2 = downstream_acc >= thresh
    if hi_p1 and hi_p2:
        return "High/High: encoder encodes the contextual distinction AND the classifier uses it."
    if hi_p1 and not hi_p2:
        return "High/Low: distinction is linearly present in the representation but the classifier head does not exploit it (bottleneck is the head)."
    if not hi_p1 and not hi_p2:
        return "Low/Low: representation limitation -- the contextual distinction is not linearly recoverable and the classifier also fails."
    return "Low/High: classifier is right without a linearly-recoverable signal in the target word -> investigate lexical/dataset cues."


def compare(examples, best, p2_rows):
    """best: probe1 best-layer dict with 'pred'. p2_rows: probe2 output rows."""
    p2 = {r["id"]: r for r in p2_rows}
    y = np.array([e["label"] for e in examples])
    p1_pred = best["pred"]
    p1_ok = (p1_pred == y).astype(int)
    buckets = {v: [] for v in CELL.values()}
    per_example = []
    for i, e in enumerate(examples):
        r = p2[e["id"]]
        cell = CELL[(int(p1_ok[i]), int(r["correct"]))]
        rec = {
            "id": e["id"], "language": e["language"], "target_word": e["target_word"],
            "label_name": e["label_name"], "sentence": e["sentence"],
            "translation": e["translation"],
            "probe1_pred": int(p1_pred[i]), "probe1_ok": int(p1_ok[i]),
            "clf_flagged": r["pred_flagged"], "clf_ok": r["correct"],
            "clf_p_toxic": r["p_toxic"], "cell": cell,
        }
        buckets[cell].append(rec)
        per_example.append(rec)
    counts = {k: len(v) for k, v in buckets.items()}
    return {"counts": counts, "buckets": buckets, "per_example": per_example}
