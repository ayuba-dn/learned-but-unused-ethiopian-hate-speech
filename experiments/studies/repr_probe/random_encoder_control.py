"""Random-encoder control for the CMCS and ICB probes. Does the linear probe read a
distinction the trained encoder holds, or can it build one from any features? Same architecture and
tokenizer as the fine-tuned encoder, weights randomly initialised (3 weight seeds), same target-mean
pooling, folds and layer choice as probe_controls.py (CMCS, by word pair) and
icb_balanced_metrics.py (ICB, by identity group). Random embeddings still identify tokens, so this
measures what architecture + token identity + the probe give without any training.
Writes out/random_encoder_control.json (resumable).
Paths (env, optional): RP_DATA_DIR (CMCS probe_dataset.json), RP_OUT_DIR (random_encoder_control.json and
the random_control/<slug>_<seed>.npz cache; a fresh RP_OUT_DIR = a fresh run), ICB_FP2_DIR (ICB inputs).
NB the resume keys/cache are NOT keyed by dataset version: reuse an RP_OUT_DIR only for the same CMCS/ICB data."""
import json, os, sys
import numpy as np
from probe1 import word_groups as P1W
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fp_icb"))
from extract import Extractor
from config import downstream_path
from probe_controls import OUT, FP2, SEEDS, best_layer, nested, summary, DATA_DIR
from icb_balanced_metrics import nested_oof

ENC = {"AfroXLMR-Social": ("AfroXLMR-Social", "AfroXLMR-Social"), "Glot500": ("glot500-base", "Glot500"),
       "AfroXLMR-base": ("afro-xlmr-base", "AfroXLMR-base")}
WEIGHT_SEEDS = [0, 1, 2]
CACHE = os.path.join(OUT, "random_control"); os.makedirs(CACHE, exist_ok=True)
RES = os.path.join(OUT, "random_encoder_control.json")


def random_extractor(path, seed):
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    torch.manual_seed(seed)
    ex = Extractor.__new__(Extractor)
    ex.path, ex.maxlen, ex.device, ex.clf, ex.has_head, ex.id2label = path, 128, "cpu", None, False, {}
    ex.tok = AutoTokenizer.from_pretrained(path)
    ex.encoder = AutoModel.from_config(AutoConfig.from_pretrained(path, output_hidden_states=True)).eval()
    ex.is_fast = ex.tok.is_fast
    return ex


def feats(ex, rows, key):
    out = []
    for e in rows:
        out.append(ex.representations(e[key], e.get("char_start"), e.get("char_end"), strategies=("target_mean",))["target_mean"])
    return np.stack(out).astype(np.float32)


def main():
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    cm = json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))
    ic = json.load(open(os.path.join(FP2, "probe_dataset.json"), encoding="utf-8"))
    yc = np.array([e["label"] for e in cm]); gc = P1W([e["pair_id"] for e in cm])
    for name, (slug, icb_slug) in ENC.items():
        d = np.load(os.path.join(FP2, f"emb_{icb_slug}_target_mean.npz"), allow_pickle=True)
        yi, gi = d["labels"].astype(int), d["identity"]
        assert (d["ids"] == np.array([e["id"] for e in ic])).all()
        for s in WEIGHT_SEEDS:
            k = f"{name}|{s}"
            if k in res: continue
            f = os.path.join(CACHE, f"{slug}_{s}.npz")
            if os.path.exists(f):
                z = np.load(f); Xc, Xi = z["Xc"], z["Xi"]
            else:
                ex = random_extractor(downstream_path(slug), s)
                Xc, Xi = feats(ex, cm, "sentence"), feats(ex, ic, "text")
                np.savez_compressed(f, Xc=Xc, Xi=Xi); del ex
            bL, bacc = best_layer(Xc, yc, gc)
            P = np.mean([nested(Xc, yc, gc, q)[0] for q in SEEDS], 0)
            pi, ch = nested_oof(Xi, yi, gi)
            res[k] = {"cmcs_best_layer": bL, "cmcs_best_acc": round(bacc, 4), "cmcs_nested": summary(yc, P),
                      "icb_nested_bal_acc": round(balanced_accuracy_score(yi, pi >= .5), 4),
                      "icb_nested_auc": round(roc_auc_score(yi, pi), 4), "icb_layers": ch}
            print(k, res[k], flush=True)
            json.dump(res, open(RES, "w"), indent=1)


if __name__ == "__main__":
    main()
