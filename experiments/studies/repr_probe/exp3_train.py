"""Experiment 3 -- tokenization, the three training regimes, and post-hoc
in-process evaluation + re-probing of the fine-tuned encoder.

Regimes (encoder fine-tuned end-to-end in all):
  baseline     : L = CE(hate)                      -- current pipeline
  multitask    : L = CE(hate) + lambda*CE(context) -- auxiliary contextual supervision
  context_only : L = CE(context)                   -- diagnostic (no HSD training)
"""
import os

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from exp3_model import MTLModel, target_mean

MAXLEN = 128
BATCH = 16
CTX_BATCH = 16
LR = 2e-5
EPOCHS = int(os.environ.get("E3_EPOCHS", 3))
SMOKE = os.environ.get("E3_SMOKE") == "1"


def _dev():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def seed_all(s=42):
    torch.manual_seed(s)
    np.random.seed(s)


def tok_afri(tok, texts, labels):
    enc = tok(texts, truncation=True, max_length=MAXLEN, padding="max_length", return_tensors="pt")
    return {"ids": enc["input_ids"], "mask": enc["attention_mask"],
            "y": torch.tensor(labels)}


def tok_coded(tok, examples):
    texts = [e["sentence"] for e in examples]
    enc = tok(texts, truncation=True, max_length=MAXLEN, padding="max_length",
              return_offsets_mapping=True, return_tensors="pt")
    offs = enc["offset_mapping"]
    N, L = enc["input_ids"].shape
    tgt = torch.zeros(N, L, dtype=torch.bool)
    for i, e in enumerate(examples):
        cs, ce = e.get("char_start"), e.get("char_end")
        if cs is None:
            continue
        for k, (a, b) in enumerate(offs[i].tolist()):
            if a == b:
                continue
            if a < ce and b > cs:
                tgt[i, k] = True
    return {"ids": enc["input_ids"], "mask": enc["attention_mask"], "tgt": tgt,
            "y": torch.tensor([e["label"] for e in examples]),
            "pair_ids": np.array([e["pair_id"] for e in examples]),
            "langs": np.array([e["language"] for e in examples]),
            "label_names": [e["label_name"] for e in examples],
            "ids_list": [e["id"] for e in examples]}


def train_regime(model_path, regime, coded_train_ex, lam=1.0, seed=42, device=None):
    device = device or _dev()
    seed_all(seed)
    from exp3_data import load_afrihate
    tok = AutoTokenizer.from_pretrained(model_path)
    if regime == "pretrained":
        return MTLModel(model_path).to(device), tok  # no training -- probe reference

    at, al = load_afrihate("train")
    if SMOKE:
        at, al = at[:400], al[:400]
    afri = tok_afri(tok, at, al)
    ctx = tok_coded(tok, coded_train_ex)
    cw = torch.tensor([len(al) / (2 * (np.array(al) == c).sum()) for c in (0, 1)],
                      dtype=torch.float32).to(device)

    model = MTLModel(model_path).to(device)
    if regime == "pretrained":
        return model, tok  # no training -- reference for the re-probe
    lossf_h = nn.CrossEntropyLoss(weight=cw)
    lossf_c = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    if regime == "context_only":
        # train encoder + ctx head on coded only (many passes; tiny set)
        n = len(ctx["y"])
        steps = EPOCHS * 30
        sched = get_cosine_schedule_with_warmup(opt, int(0.06 * steps), steps)
        model.train()
        for st in range(steps):
            idx = np.random.permutation(n)[:CTX_BATCH]
            ids, mask, tg = ctx["ids"][idx].to(device), ctx["mask"][idx].to(device), ctx["tgt"][idx].to(device)
            logit = model.forward_ctx(ids, mask, tg)
            loss = lossf_c(logit, ctx["y"][idx].to(device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        return model, tok

    # baseline / multitask: iterate AfriHate; multitask also draws coded batches.
    # Stability: gradient clipping (max-norm 1.0, matching the HF-Trainer default the
    # reference checkpoints used) + a held-out AfriHate val split for best-checkpoint
    # selection, so fixed-epoch runs don't land in divergent basins.
    ally = np.array(al)
    tr_i, va_i = train_test_split(np.arange(len(ally)), test_size=0.08, stratify=ally,
                                  random_state=seed)
    N = len(tr_i)
    nsteps = EPOCHS * ((N + BATCH - 1) // BATCH)
    sched = get_cosine_schedule_with_warmup(opt, int(0.06 * nsteps), nsteps)
    cn = len(ctx["y"])
    n_afri_batches = (N + BATCH - 1) // BATCH
    n_ctx_batches = max(1, cn // CTX_BATCH)
    ctx_every = max(1, n_afri_batches // n_ctx_batches)

    def _val_f1():
        model.eval()
        preds = []
        with torch.no_grad():
            for j in range(0, len(va_i), 64):
                b = va_i[j:j + 64]
                lg = model.forward_hsd(afri["ids"][b].to(device), afri["mask"][b].to(device))
                preds += lg.argmax(-1).cpu().tolist()
        model.train()
        from sklearn.metrics import f1_score
        return f1_score(ally[va_i], preds, average="macro")

    best_f1, best_state = -1, None
    step = 0
    model.train()
    for ep in range(EPOCHS):
        perm = tr_i[np.random.permutation(N)]
        for i in range(0, N, BATCH):
            idx = perm[i:i + BATCH]
            ids, mask, y = afri["ids"][idx].to(device), afri["mask"][idx].to(device), afri["y"][idx].to(device)
            loss = lossf_h(model.forward_hsd(ids, mask), y)
            if regime == "multitask" and lam > 0 and step % ctx_every == 0:
                cidx = np.random.permutation(cn)[:CTX_BATCH]
                clog = model.forward_ctx(ctx["ids"][cidx].to(device), ctx["mask"][cidx].to(device),
                                         ctx["tgt"][cidx].to(device))
                loss = loss + lam * lossf_c(clog, ctx["y"][cidx].to(device))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            step += 1
        f1 = _val_f1()
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, tok


# ---------------- evaluation ----------------
@torch.no_grad()
def hsd_predict(model, tok, texts, device=None):
    device = device or _dev()
    model.eval()
    preds, probs = [], []
    for i in range(0, len(texts), 64):
        enc = tok(texts[i:i + 64], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
        logit = model.forward_hsd(enc["input_ids"].to(device), enc["attention_mask"].to(device))
        pr = torch.softmax(logit, -1)
        preds += pr.argmax(-1).cpu().tolist()
        probs += pr[:, 1].cpu().tolist()
    return np.array(preds), np.array(probs)


@torch.no_grad()
def extract_alllayer(model, tok, examples, pooling="target_mean", device=None):
    """Target-mean (or CLS) features per layer from the trained encoder -> [N,Lyr,H]."""
    device = device or _dev()
    model.eval()
    c = tok_coded(tok, examples)
    feats = []
    for i in range(0, len(examples), 32):
        ids = c["ids"][i:i + 32].to(device)
        mask = c["mask"][i:i + 32].to(device)
        tg = c["tgt"][i:i + 32].to(device)
        hs = model.enc(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
        H = torch.stack(hs, 0)  # [Lyr, B, L, H]
        if pooling == "cls":
            f = H[:, :, 0, :]
        else:
            m = tg.unsqueeze(0).unsqueeze(-1).float()
            f = (H * m).sum(2) / m.sum(2).clamp(min=1)  # [Lyr,B,H]
        feats.append(f.permute(1, 0, 2).cpu().numpy())  # [B,Lyr,H]
    X = np.concatenate(feats, 0)
    return X, c["y"].numpy(), c["pair_ids"], c["langs"], c["label_names"], c["ids_list"]
