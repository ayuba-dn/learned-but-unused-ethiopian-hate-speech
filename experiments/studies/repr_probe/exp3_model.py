"""Experiment 3 -- shared-encoder multi-task model.

  encoder (fine-tuned)
    |-- HSD head   : standard CLS classification head  -> hate/not         (AfriHate)
    |-- context head: linear on target-word mean-pool   -> literal/figurative (coded)

The context head reads the TARGET-WORD representation (mean of its wordpieces),
matching the Experiment-1 probe, so its gradient pushes the encoder to make the
contextual distinction linearly accessible. Crucially the context head shares NO
parameters with the HSD head: any gain in HSD coded-hate detection must travel
through the shared ENCODER, which the re-probe then measures.
"""
import torch
import torch.nn as nn
from transformers import AutoModel


class ClsHead(nn.Module):
    """Standard RoBERTa/XLM-R sequence-classification head on CLS."""
    def __init__(self, H, p=0.1):
        super().__init__()
        self.dense = nn.Linear(H, H)
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def forward(self, cls):
        return self.out(self.drop(torch.tanh(self.dense(self.drop(cls)))))


class CtxHead(nn.Module):
    """Deliberately simple linear context head on the pooled target word."""
    def __init__(self, H, p=0.1):
        super().__init__()
        self.drop = nn.Dropout(p)
        self.out = nn.Linear(H, 2)

    def forward(self, pooled):
        return self.out(self.drop(pooled))


def target_mean(hidden, tgt_mask):
    m = tgt_mask.unsqueeze(-1).float()
    return (hidden * m).sum(1) / m.sum(1).clamp(min=1)


class MTLModel(nn.Module):
    def __init__(self, model_path):
        super().__init__()
        self.enc = AutoModel.from_pretrained(model_path)
        H = self.enc.config.hidden_size
        self.hsd = ClsHead(H)
        self.ctx = CtxHead(H)

    def encode(self, ids, mask, all_layers=False):
        out = self.enc(input_ids=ids, attention_mask=mask, output_hidden_states=all_layers)
        return out

    def forward_hsd(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.hsd(h[:, 0])

    def forward_ctx(self, ids, mask, tgt):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        return self.ctx(target_mean(h, tgt))
