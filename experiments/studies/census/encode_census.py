"""Run 1: deployed P(toxic) of the 11 working classifiers on every census text.
Census texts = public posts (EthioHate am/or, uhhlt, Afaan Oromoo HS 'oromo7', TiALD) with public duplicates removed,
plus AfriHate test (thresholds). Internal AfriHate fine-tunes: all texts. External classifiers: texts in their
model-card languages only (calibrated as in fp_icb/icb_eval.run_external). AfroXLMR-large is skipped (constant output).
Writes out/texts.parquet once and out/scores/<slug>.npz (texts, P). Resumable. Prints CENSUS_DONE."""
import os, sys
import numpy as np
import pandas as pd
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "fp_icb"))
import icb_eval as E  # noqa: E402
TEXTS = os.path.join(os.environ.get("ES_OUT_DIR") or os.path.join(ROOT, "paper_pipeline", "results", "release-4c8ad985", "error_scope"), "texts.parquet")
SETS = ["ethiohate", "uhhlt", "oromo7", "tiald", "afri_test"]
SKIP = {"afro-xlmr-large"}
# Output folder: results/<release>/census when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = os.environ.get("CENSUS_OUT") or (os.path.join(os.environ["PAPER_RESULTS"], "census")
                                          if os.environ.get("PAPER_RESULTS") else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
OUT = OUTDIR
os.makedirs(os.path.join(OUT, "scores"), exist_ok=True)


def frame():
    f = os.path.join(OUT, "texts.parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    t = pd.read_parquet(TEXTS)
    t = t[t.set.isin(SETS)].copy()
    t = t[~t["dup"].fillna(False).astype(bool)]
    t["text"] = t.text.astype(str)
    t = t[["set", "row", "lang", "gold", "text", "seen_by"]].reset_index(drop=True)
    t.to_parquet(f); return t


@torch.no_grad()
def internal(path, txts, dev, bs=64):
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path).to(dev).eval()
    order = np.argsort([len(x) for x in txts]); P = np.zeros(len(txts), np.float32)
    for s in range(0, len(txts), bs):
        idx = order[s:s + bs]
        b = tok([txts[i] for i in idx], truncation=True, max_length=E.MAXLEN, padding=True, return_tensors="pt").to(dev)
        P[idx] = torch.softmax(m(**b).logits.float(), -1)[:, E.HATE_IDX].cpu().numpy()
        if s % (bs * 200) == 0:
            print(f"  {os.path.basename(path)} {s}/{len(txts)}", flush=True)
    del m
    if dev == "mps":
        torch.mps.empty_cache()
    return P


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    t = frame()
    print("census texts:", t.groupby(["set", "lang"]).size().to_dict(), flush=True)
    U = t.drop_duplicates("text")
    T = U.text.tolist()
    for slug in E.MODELS:
        f = os.path.join(OUT, "scores", slug + ".npz")
        if slug in SKIP or os.path.exists(f):
            continue
        P = internal(os.path.join(E.CKPT, slug), T, dev)
        np.savez(f, texts=np.array(T, dtype=object), P=P); print(slug, "done", flush=True)
    for hub in E.EXTERNAL:
        f = os.path.join(OUT, "scores", hub.replace("/", "__") + ".npz")
        if os.path.exists(f):
            continue
        rows = [{"text": x, "language": lg} for x, lg in zip(U.text, U.lang)]
        langs = E.EXT_LANGS.get(hub, list(E.CAL))
        rows = [r for r in rows if r["language"] in langs]
        _, ptox, _, mask, cov = E.run_external(hub, rows, dev)
        m = np.array(mask, bool)
        np.savez(f, texts=np.array([r["text"] for r in rows], dtype=object)[m], P=np.array(ptox, np.float32)[m])
        print(hub, "done", cov, flush=True)
    print("CENSUS_DONE", flush=True)


if __name__ == "__main__":
    main()
