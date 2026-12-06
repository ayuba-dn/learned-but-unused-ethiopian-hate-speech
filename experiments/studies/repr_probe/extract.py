"""Frozen-encoder representation extraction.

The encoder is loaded once, frozen, and run with output_hidden_states=True so we
get every transformer layer in a single forward pass. For each example we can
extract:
  - target_mean : mean of the wordpiece vectors covering the target word span
                  (the diagnostic representation of interest -- default)
  - cls         : the [CLS]/<s> vector
  - mean_pool   : attention-mask mean over all tokens (whole-sentence)

Returns, per example, an array of shape [n_layers, hidden] for the chosen
strategy (or all strategies). This module is model-agnostic and reused across
experiments: pass any HF encoder path/id.
"""
import numpy as np
import torch

_CACHE = {}


class Extractor:
    def __init__(self, model_path, maxlen=128, device="cpu", with_head=True):
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

        self.path = model_path
        self.maxlen = maxlen
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_path)
        # with_head=True: load the fine-tuned classification head (also serves
        # Probe 2). with_head=False: representation-only (MLM / CPT encoders that
        # have no HSD head) -- load the bare encoder so no random head is created.
        self.clf = None
        self.has_head = False
        self.id2label = {}
        if with_head:
            try:
                self.clf = AutoModelForSequenceClassification.from_pretrained(
                    model_path, output_hidden_states=True
                ).to(device).eval()
                self.encoder = self.clf.base_model
                self.has_head = True
                if getattr(self.clf.config, "id2label", None):
                    self.id2label = {int(k): v for k, v in self.clf.config.id2label.items()}
            except Exception:
                with_head = False
        if not self.has_head:
            self.encoder = AutoModel.from_pretrained(
                model_path, output_hidden_states=True
            ).to(device).eval()
        for p in (self.clf or self.encoder).parameters():
            p.requires_grad_(False)
        self.is_fast = getattr(self.tok, "is_fast", False)

    # ---- token span location -------------------------------------------------
    def _wp_indices_for_span(self, enc, char_start, char_end):
        """Wordpiece indices whose char offsets overlap [char_start, char_end)."""
        offsets = enc["offset_mapping"][0].tolist()
        idxs = []
        for i, (a, b) in enumerate(offsets):
            if a == b:  # special tokens / empty
                continue
            if a < char_end and b > char_start:
                idxs.append(i)
        return idxs

    # ---- core ----------------------------------------------------------------
    @torch.no_grad()
    def representations(self, sentence, char_start=None, char_end=None,
                        strategies=("target_mean", "cls", "mean_pool")):
        """Return {strategy: ndarray[n_layers, hidden]} for one example."""
        kw = dict(truncation=True, max_length=self.maxlen, return_tensors="pt")
        if self.is_fast:
            enc = self.tok(sentence, return_offsets_mapping=True, **kw)
            offsets_present = True
        else:
            enc = self.tok(sentence, **kw)
            offsets_present = False
        model_in = {k: v.to(self.device) for k, v in enc.items() if k != "offset_mapping"}
        out = self.encoder(**model_in)
        hs = out.hidden_states  # tuple len n_layers+1, each [1, seq, hid]
        H = torch.stack(hs, dim=0)[:, 0]  # [n_layers, seq, hid]
        mask = model_in["attention_mask"][0].bool()  # [seq]

        res = {}
        # target-word span indices
        tgt_idx = None
        if char_start is not None and offsets_present:
            tgt_idx = self._wp_indices_for_span(enc, char_start, char_end)
        if not tgt_idx:
            # fallback: locate the word's token subsequence by re-encoding, else
            # use mean_pool as the target representation.
            tgt_idx = None

        for strat in strategies:
            if strat == "cls":
                res[strat] = H[:, 0, :].cpu().numpy()
            elif strat == "mean_pool":
                m = mask.unsqueeze(0).unsqueeze(-1).float()  # [1,seq,1]
                summed = (H * m).sum(dim=1)
                res[strat] = (summed / m.sum(dim=1).clamp(min=1)).cpu().numpy()
            elif strat == "target_mean":
                if tgt_idx:
                    res[strat] = H[:, tgt_idx, :].mean(dim=1).cpu().numpy()
                    res["_target_ok"] = np.array([1.0])
                else:  # graceful fallback to mean_pool, flagged
                    m = mask.unsqueeze(0).unsqueeze(-1).float()
                    res[strat] = ((H * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)).cpu().numpy()
                    res["_target_ok"] = np.array([0.0])
        return res

    # ---- downstream (Probe 2) ------------------------------------------------
    @torch.no_grad()
    def classify(self, sentences, batch=32):
        """Return (pred_idx, confidence, probs) for the fine-tuned head."""
        assert self.has_head, f"{self.path} has no classification head"
        preds, confs, allprobs = [], [], []
        for i in range(0, len(sentences), batch):
            b = self.tok(sentences[i:i + batch], truncation=True,
                         max_length=self.maxlen, padding=True, return_tensors="pt")
            b = {k: v.to(self.device) for k, v in b.items()}
            logits = self.clf(**b).logits
            probs = torch.softmax(logits, dim=-1)
            p = probs.argmax(-1)
            preds += p.cpu().tolist()
            confs += probs.max(-1).values.cpu().tolist()
            allprobs += probs.cpu().tolist()
        return preds, confs, allprobs

    def hate_index(self):
        """Index of the 'hate/abusive/offensive' class from id2label, else 1."""
        for i, lab in self.id2label.items():
            l = str(lab).lower()
            if any(t in l for t in ("hate", "abus", "offens", "toxic", "1")):
                if l not in ("normal", "neutral", "not_hate", "clean"):
                    return i
        return 1


def get_extractor(model_path, maxlen=128, with_head=True):
    key = (model_path, with_head)
    if key not in _CACHE:
        _CACHE[key] = Extractor(model_path, maxlen=maxlen, with_head=with_head)
    return _CACHE[key]
