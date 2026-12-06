"""Probe 1 -- linear recoverability of contextual meaning (literal vs figurative)
from the FROZEN target-word representation, layer by layer.

Deliberately simple linear probe (L2 logistic regression) with standardisation.
Group-by-word cross-validation (both sentences of a word stay together) so the
probe must generalise the *contextual distinction* to unseen words rather than
memorising lexical identity. We report out-of-fold predictions (every example
predicted exactly once, by a fold that never saw its word) so results feed the
Probe1-vs-Probe2 comparison honestly.

Interpretation: high accuracy => the literal/figurative distinction is *linearly
recoverable* from the representation. It does NOT license "the encoder
understands figurative language".
"""
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import DATA_DIR, SEED


def word_groups(pair_ids):
    """CV groups for CMCS: one group per (language, target word), so every pair that shares a word
    falls in the same fold and the probe is tested on words it has not seen. (47 target
    words occur in more than one of the 396 pairs; grouping by pair_id let them cross folds.)"""
    ex = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    m = {str(e["pair_id"]): f'{e["language"]}|{e["target_word"].strip().lower()}' for e in ex}
    return np.array([m[str(p)] for p in pair_ids])


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def _cv_oof(Xl, y, groups, n_splits=5):
    """Out-of-fold predictions + probabilities for one layer."""
    oof_pred = np.full(len(y), -1)
    oof_proba = np.zeros(len(y))
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    for tr, te in skf.split(Xl, y, groups):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"),
        )
        clf.fit(Xl[tr], y[tr])
        oof_pred[te] = clf.predict(Xl[te])
        oof_proba[te] = clf.predict_proba(Xl[te])[:, 1]
    return oof_pred, oof_proba


def layerwise(X, y, groups, n_splits=5):
    """X: [n, n_layers, hid]. Returns per-layer metrics + best-layer oof."""
    n, n_layers, _ = X.shape
    layers = []
    best = None
    for L in range(n_layers):
        pred, proba = _cv_oof(X[:, L, :], y, groups, n_splits)
        acc = float((pred == y).mean())
        lo, hi = wilson((pred == y).sum(), n)
        m = {
            "layer": L,
            "accuracy": round(acc, 4),
            "acc_lo": round(lo, 4),
            "acc_hi": round(hi, 4),
            "macro_f1": round(f1_score(y, pred, average="macro", zero_division=0), 4),
            "macro_precision": round(precision_score(y, pred, average="macro", zero_division=0), 4),
            "macro_recall": round(recall_score(y, pred, average="macro", zero_division=0), 4),
            "fig_f1": round(f1_score(y, pred, pos_label=1, zero_division=0), 4),
        }
        layers.append(m)
        if best is None or acc > best["accuracy"]:
            best = {"layer": L, "accuracy": acc, "pred": pred, "proba": proba}
    return layers, best
