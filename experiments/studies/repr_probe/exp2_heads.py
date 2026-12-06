"""Experiment 2 -- classification heads.

Every head maps frozen features (tokens [B,L,H], mask [B,L], optional target mask
[B,L]) -> logits [B,2]. The encoder is never part of these modules. Adding a new
head = adding one nn.Module and registering it in HEADS.

Design notes:
  - Baseline == the standard XLM-R/RoBERTa sequence-classification head
    (Linear->tanh->Dropout->Linear on CLS) -- what the deployed models use.
  - CLS-based heads (linear, mlp) isolate capacity given the pooled CLS summary.
  - Pooling heads (mean, attn, target_attn) change WHICH tokens inform the
    decision -- the hypothesis being the CLS summary discards the target-word
    contextual signal that Experiment 1 showed is present.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_mean(tokens, mask):
    m = mask.unsqueeze(-1).float()
    return (tokens * m).sum(1) / m.sum(1).clamp(min=1)


class LinearHead(nn.Module):
    """Head 1: single linear layer on CLS."""
    pooling = "cls"

    def __init__(self, H, p=0.1):
        super().__init__()
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def forward(self, tokens, mask, tgt=None):
        return self.out(self.drop(tokens[:, 0]))


class MLPHead(nn.Module):
    """Head 2: two-layer MLP on CLS (Linear->GELU->Dropout->Linear)."""
    pooling = "cls"

    def __init__(self, H, p=0.1):
        super().__init__()
        self.fc1 = nn.Linear(H, H)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def forward(self, tokens, mask, tgt=None):
        x = self.drop(F.gelu(self.fc1(tokens[:, 0])))
        return self.out(x)


class BaselineHead(nn.Module):
    """Baseline: the standard RoBERTa/XLM-R classification head on CLS
    (Linear->tanh->Dropout->Linear) -- the architecture the deployed HSD models use."""
    pooling = "cls"

    def __init__(self, H, p=0.1):
        super().__init__()
        self.dense = nn.Linear(H, H)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def forward(self, tokens, mask, tgt=None):
        x = tokens[:, 0]
        x = self.drop(torch.tanh(self.dense(self.drop(x))))
        return self.out(x)


class MeanPoolHead(nn.Module):
    """Head 4: masked mean over all contextual tokens -> linear."""
    pooling = "mean"

    def __init__(self, H, p=0.1):
        super().__init__()
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def forward(self, tokens, mask, tgt=None):
        return self.out(self.drop(_masked_mean(tokens, mask)))


class AttnPoolHead(nn.Module):
    """Head 3: learned attention pooling over all tokens -> linear.
    A single learned query scores each token; softmax over valid tokens gives a
    weighted sum. This is the learnable, data-driven generalisation of picking
    'the important token(s)'."""
    pooling = "attn"

    def __init__(self, H, p=0.1):
        super().__init__()
        self.score = nn.Linear(H, 1)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def _pool(self, tokens, mask, bias=None):
        s = self.score(tokens).squeeze(-1)  # [B,L]
        if bias is not None:
            s = s + bias
        s = s.masked_fill(~mask, float("-inf"))
        w = torch.softmax(s, dim=1).unsqueeze(-1)  # [B,L,1]
        return (tokens * w).sum(1), w.squeeze(-1)

    def forward(self, tokens, mask, tgt=None):
        pooled, _ = self._pool(tokens, mask)
        return self.out(self.drop(pooled))


class TargetAttnHead(AttnPoolHead):
    """Head 5 (optional): target-aware attention pooling. Same learned attention
    but with a learnable additive bias on tokens flagged as culturally-significant
    (the target-word wordpieces). At AfriHate train time few/no tokens are flagged
    (bias inert); at coded eval it can up-weight the target word. Falls back to
    plain attention when no target mask is supplied."""
    pooling = "attn_tgt"

    def __init__(self, H, p=0.1):
        super().__init__(H, p)
        self.tgt_bias = nn.Parameter(torch.zeros(1))

    def forward(self, tokens, mask, tgt=None):
        bias = None
        if tgt is not None:
            bias = tgt.float() * self.tgt_bias
        pooled, _ = self._pool(tokens, mask, bias=bias)
        return self.out(self.drop(pooled))


HEADS = {
    "baseline": BaselineHead,
    "linear": LinearHead,
    "mlp": MLPHead,
    "meanpool": MeanPoolHead,
    "attn": AttnPoolHead,
    "target_attn": TargetAttnHead,
}
