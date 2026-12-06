"""Experiment 2 -- identical-protocol head training on frozen features.

Every head is trained with the SAME optimiser / lr / batch / epochs / early-stop
on the SAME cached AfriHate features. The only thing that changes is the head
module. We then evaluate on the AfriHate test set and on the coded benchmark.

Also provides group-by-word CV linear/MLP probes for:
  (a) the recovery CEILING per pooling (supervision-matched, trained on coded),
  (b) the 'linear head trained only on coded data' diagnostic.
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from exp2_features import FEAT_DIR
from exp2_heads import HEADS

SEED = 42
LR = 1e-3
WD = 0.01
BATCH = 64
MAX_EPOCHS = 50
PATIENCE = 6


def _set_seed():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def load_feats(slug, split):
    d = os.path.join(FEAT_DIR, slug)
    tok = np.load(os.path.join(d, f"{split}_tokens.npy"), mmap_mode="r")
    mask = np.load(os.path.join(d, f"{split}_mask.npy"), mmap_mode="r")
    labels = np.load(os.path.join(d, f"{split}_labels.npy"))
    tgt = None
    tp = os.path.join(d, f"{split}_tgt.npy")
    if os.path.exists(tp):
        tgt = np.load(tp, mmap_mode="r")
    meta = {}
    mp = os.path.join(d, f"{split}_meta.json")
    if os.path.exists(mp):
        meta = json.load(open(mp))
    return tok, mask, labels, tgt, meta


def _batch(tok, mask, tgt, idx, device):
    t = torch.from_numpy(np.asarray(tok[idx])).float().to(device)
    m = torch.from_numpy(np.asarray(mask[idx])).bool().to(device)
    g = torch.from_numpy(np.asarray(tgt[idx])).bool().to(device) if tgt is not None else None
    return t, m, g


@torch.no_grad()
def _predict(head, tok, mask, tgt, device):
    head.eval()
    N = len(mask)
    probs = np.zeros((N, 2), dtype=np.float32)
    for i in range(0, N, 256):
        idx = np.arange(i, min(i + 256, N))
        t, m, g = _batch(tok, mask, tgt, idx, device)
        probs[idx] = torch.softmax(head(t, m, g), -1).cpu().numpy()
    return probs


def train_head(head_name, slug, device="cpu"):
    _set_seed()
    tok, mask, y, tgt, _ = load_feats(slug, "afri_train")
    H = tok.shape[-1]
    # class weights for imbalance
    cw = torch.tensor([len(y) / (2 * (y == c).sum()) for c in (0, 1)], dtype=torch.float32)
    tr, va = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=SEED)

    head = HEADS[head_name](H).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=WD)
    lossf = nn.CrossEntropyLoss(weight=cw.to(device))
    best_f1, best_state, bad = -1, None, 0
    for ep in range(MAX_EPOCHS):
        head.train()
        perm = np.random.permutation(tr)
        for i in range(0, len(perm), BATCH):
            idx = np.sort(perm[i:i + BATCH])
            t, m, g = _batch(tok, mask, tgt, idx, device)
            opt.zero_grad()
            loss = lossf(head(t, m, g), torch.from_numpy(y[idx]).long().to(device))
            loss.backward()
            opt.step()
        vp = _predict(head, tok, mask, tgt, device)[va].argmax(1)
        f1 = f1_score(y[va], vp, average="macro")
        if f1 > best_f1 + 1e-4:
            best_f1, best_state, bad = f1, {k: v.detach().clone() for k, v in head.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    head.load_state_dict(best_state)
    return head, best_f1, ep + 1


# ---------- group-CV linear/MLP probe on coded (ceiling & supervision diagnostic) ----------
def _pool_np(tok, mask, tgt, pooling):
    tok = np.asarray(tok).astype(np.float32)
    mask = np.asarray(mask)
    if pooling == "cls":
        return tok[:, 0]
    if pooling == "mean":
        m = mask[:, :, None]
        return (tok * m).sum(1) / np.clip(m.sum(1), 1, None)
    if pooling == "target_mean":
        g = np.asarray(tgt)
        gm = g[:, :, None].astype(np.float32)
        denom = np.clip(gm.sum(1), 1, None)
        pooled = (tok * gm).sum(1) / denom
        # fall back to mean where no target token
        no = (g.sum(1) == 0)
        if no.any():
            m = mask[:, :, None]
            pooled[no] = ((tok * m).sum(1) / np.clip(m.sum(1), 1, None))[no]
        return pooled
    raise ValueError(pooling)


def coded_cv_probe(slug, pooling="cls", clf="linear"):
    """Group-by-word CV probe trained ON the coded labels -> OOF preds.
    Used as the recovery ceiling (pooling-matched) and the supervision diagnostic."""
    tok, mask, y, tgt, meta = load_feats(slug, "coded")
    X = _pool_np(tok, mask, tgt, pooling)
    groups = np.array(meta["pair_ids"])
    oof = np.full(len(y), -1)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tri, tei in skf.split(X, y, groups):
        if clf == "linear":
            model = make_pipeline(StandardScaler(),
                                  LogisticRegression(max_iter=2000, class_weight="balanced"))
        else:  # small MLP
            from sklearn.neural_network import MLPClassifier
            model = make_pipeline(StandardScaler(),
                                  MLPClassifier(hidden_layer_sizes=(256,), max_iter=800,
                                                random_state=SEED))
        model.fit(X[tri], y[tri])
        oof[tei] = model.predict(X[tei])
    return oof, y, meta
