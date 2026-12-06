"""Assemble the Experiment-1 probing dataset from the coded_terms minimal pairs.

Each coded_terms row gives the SAME target word in two contexts:
  - literal   (harmless_example)  -> label 0
  - figurative (harmful_example)  -> label 1
We emit one example per (row, context). Because a word appears once literal and
once figurative, word identity is *uninformative* about the label -- the probe
cannot cheat via lexical memorisation, and we additionally use group-by-word
cross-validation downstream so the probe must generalise to unseen words.

Fields per example:
  id, pair_id, language, target_word, meaning, label (0/1), label_name,
  sentence, translation (gloss), char_start, char_end, offset_ok
"""
import json
import os
import unicodedata

from config import DATA_DIR, LABELS


def _norm(s):
    return unicodedata.normalize("NFC", s or "").strip()


def locate_target(sentence, word):
    """Return (start, end, ok). Robust to Ethiopic morphological attachment.

    Strategy: exact substring; else the longest word-suffix that occurs (handles
    a prepended prefix like እ-/በ-/ን-); else the whitespace token with the largest
    shared substring; else (None, None, False) -> caller falls back to a
    sentence-level strategy for that example.
    """
    s, w = _norm(sentence), _norm(word)
    if not w:
        return None, None, False
    i = s.find(w)
    if i >= 0:
        return i, i + len(w), True
    # try trimming a leading char off the target (attached prefix on the token)
    for k in range(1, min(3, len(w))):
        i = s.find(w[k:])
        if i >= 0 and len(w) - k >= 2:
            return i, i + len(w) - k, True
    # try trimming a trailing char (attached suffix)
    for k in range(1, min(3, len(w))):
        i = s.find(w[: len(w) - k])
        if i >= 0 and len(w) - k >= 2:
            return i, i + len(w) - k, True
    # fall back: token with max shared prefix length
    best, best_span = 0, None
    pos = 0
    for tok in s.split():
        start = s.find(tok, pos)
        pos = start + len(tok)
        shared = 0
        for a, b in zip(tok, w):
            if a == b:
                shared += 1
            else:
                break
        if shared > best and shared >= 2:
            best, best_span = shared, (start, start + len(tok))
    if best_span:
        return best_span[0], best_span[1], True
    return None, None, False


def build(raw_path=None, statuses=None):
    raw_path = raw_path or os.path.join(DATA_DIR, "coded_terms_raw.json")
    rows = json.load(open(raw_path, encoding="utf-8"))
    examples = []
    dropped = []
    for pid, r in enumerate(rows):
        if statuses and r.get("status") not in statuses:
            continue
        lit, fig = _norm(r["literal"]), _norm(r["figurative"])
        word = _norm(r["word"])
        # guard against malformed rows where the two contexts are identical
        if lit == fig or not lit or not fig:
            dropped.append({"pair_id": pid, "word": word, "reason": "identical_or_empty"})
            continue
        for ctx, sent, gloss, label_name in [
            ("literal", lit, r.get("literal_gloss", ""), "literal"),
            ("figurative", fig, r.get("figurative_gloss", ""), "figurative"),
        ]:
            cs, ce, ok = locate_target(sent, word)
            examples.append({
                "id": f"{pid}_{ctx}",
                "pair_id": pid,
                "language": r["language"],
                "target_word": word,
                "meaning": r.get("meaning", ""),
                "label": LABELS[label_name],
                "label_name": label_name,
                "sentence": sent,
                "translation": _norm(gloss),
                "char_start": cs,
                "char_end": ce,
                "offset_ok": ok,
                "status": r.get("status", ""),
            })
    return examples, dropped


if __name__ == "__main__":
    from collections import Counter
    import sys

    statuses = None
    if len(sys.argv) > 1 and sys.argv[1] == "--approved":
        statuses = {"approved"}
    ex, dropped = build(statuses=statuses)
    out = os.path.join(DATA_DIR, "probe_dataset.json")
    json.dump(ex, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"examples: {len(ex)}  (from {len(ex)//2} pairs)  dropped_pairs: {len(dropped)}")
    print("by language:", Counter(e["language"] for e in ex))
    print("by label:", Counter(e["label_name"] for e in ex))
    print("offset match rate: %.1f%%" % (100 * sum(e["offset_ok"] for e in ex) / len(ex)))
    miss = [e["id"] for e in ex if not e["offset_ok"]]
    print("offset misses (fall back to sentence strategy):", miss[:20], "..." if len(miss) > 20 else "")
    print("wrote", out)
