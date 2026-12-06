"""One forward pass per encoder over texts.parquet.

For each text, save the deployed head's P(toxic) (head D) and the mean-pooled
last-layer features of the SAME fine-tuned/deployed body (input to heads B, R).
Usage: python encode.py <slug>...          -> enc/<slug>/{ptox.npy, feats.npy (fp16)}
       python encode.py --pre <slug>...    -> same for texts_pre.parquet, files *_pre.npy
       python encode.py --icb <slug>...    -> same for texts_icb.parquet (ICB), files *_icb.npy
Paths (env, optional): ES_OUT_DIR -> texts*.parquet read from and enc/<slug>/ written under it (default error_scope/).
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import es_paths
FT = os.path.abspath(os.path.join(HERE, "..", "encoder_pilot", "afrihate_ft_binary"))
MODELS = {  # slug -> (path, index of the toxic class)
    "AfroXLMR-Social": (f"{FT}/AfroXLMR-Social", 1),
    "afro-xlmr-base": (f"{FT}/afro-xlmr-base", 1),
    "mbert": (f"{FT}/bert-base-multilingual-cased", 1),
    "textdetox-xlmr-large": ("textdetox/xlmr-large-toxicity-classifier-v2", 1),
}
MAXLEN, BATCH = 128, 32


@torch.no_grad()
def main(slug, suffix=""):
    path, tox = MODELS[slug]
    out = es_paths.out("enc", slug)
    os.makedirs(out, exist_ok=True)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
    texts = pd.read_parquet(es_paths.out(f"texts{suffix}.parquet"))["text"].tolist()
    # sort by length so batches pad less; restore order on save
    order = np.argsort([len(t) for t in texts])
    N, H = len(texts), model.config.hidden_size
    ptox = np.zeros(N, np.float32)
    feats = np.zeros((N, H), np.float16)
    t0 = time.time()
    for b in range(0, N, BATCH):
        idx = order[b:b + BATCH]
        enc = tok([texts[i] for i in idx], truncation=True, max_length=MAXLEN,
                  padding=True, return_tensors="pt").to(dev)
        o = model(**enc, output_hidden_states=True)
        ptox[idx] = torch.softmax(o.logits.float(), -1)[:, tox].cpu().numpy()
        m = enc["attention_mask"].unsqueeze(-1).float()
        h = (o.hidden_states[-1].float() * m).sum(1) / m.sum(1).clamp(min=1)
        feats[idx] = h.cpu().numpy().astype(np.float16)
        if (b // BATCH) % 200 == 0:
            print(f"[{slug}] {b}/{N}  {time.time() - t0:.0f}s", flush=True)
    np.save(os.path.join(out, f"ptox{suffix}.npy"), ptox)
    np.save(os.path.join(out, f"feats{suffix}.npy"), feats)
    print(f"[{slug}] done {N} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    suffix = {"--pre": "_pre", "--icb": "_icb"}.get(args[0], "") if args else ""
    for s in [a for a in args if a not in ("--pre", "--icb")] or MODELS:
        main(s, suffix)
