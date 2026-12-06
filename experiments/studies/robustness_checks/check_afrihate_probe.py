"""Robustness check: the missing cell of the probe-vs-head comparison.
Is the probe-head gap about the training data or about the features? Uses saved release outputs only (no GPU):
  AfriHate-trained, frozen features: the exp2 heads (linear / MLP on CLS, mean-pool, target-token attention) trained
    on AfriHate over the frozen last-layer tokens of the same encoder, scored on CMCS (saved p_toxic; seeds 21, 1, 7).
  CMCS-trained, the SAME features: a probe (logistic regression, probe_controls.lr) on the target-word mean of those
    exp2 last-layer tokens of the PRETRAINED encoder, word-grouped folds, 3 fold seeds, as in probe_controls.py.
  For reference, the paper's probe (fine-tuned encoder, nested layer) from emb_<slug>_target_mean.npz.
  (18 Nov: first version compared with the fine-tuned-encoder probe; exp2 features are pretrained, so fixed.)
Writes out/check_afrihate_probe.json."""
import json, os, sys
import numpy as np
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RELJ = json.load(open(os.path.join(ROOT, "paper_pipeline", "data", "RELEASE.json")))
RES = os.path.join(ROOT, "paper_pipeline", "results", RELJ["release"])
os.environ["RP_DATA_DIR"] = os.path.join(ROOT, "paper_pipeline", "data", "cmcs", RELJ["datasets"]["cmcs"])
os.environ["RP_OUT_DIR"] = os.path.join(RES, "out")
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "repr_probe"))
import probe_controls as PC  # noqa: E402
from probe1 import word_groups  # noqa: E402
OUT = os.environ.get("CHECKS_OUT") or os.path.join(HERE, "out"); os.makedirs(OUT, exist_ok=True)


def main():
    res = {"release": RELJ["release"]}
    for slug in ("afro-xlmr-base", "AfroXLMR-Social"):
        feat = os.path.join(RES, "exp2", "feat", slug)
        y = np.load(os.path.join(feat, "coded_labels.npy")).astype(int)
        meta = json.load(open(os.path.join(feat, "coded_meta.json")))
        r = {"afrihate_trained": {}}
        for sd, path in (("21", os.path.join(RES, "exp2", f"results_{slug}.json")),
                         ("1", os.path.join(RES, "exp2", "seed_1", f"results_{slug}.json")),
                         ("7", os.path.join(RES, "exp2", "seed_7", f"results_{slug}.json"))):
            if not os.path.exists(path):
                continue
            for h, v in json.load(open(path))["heads"].items():
                p = np.asarray(v["coded"]["p_toxic"], float)
                r["afrihate_trained"].setdefault(h, {})[sd] = float(roc_auc_score(y, p))
        for h, v in r["afrihate_trained"].items():
            v["mean"] = float(np.mean(list(v.values())))
        d = np.load(os.path.join(PC.OUT, f"emb_{slug}_target_mean.npz"), allow_pickle=True)
        X, yy = d["X"], d["labels"].astype(int)
        same_order = bool((np.asarray(d["ids"]).astype(str) == np.asarray(meta["ids"]).astype(str)).all())
        assert same_order and (yy == y).all()
        G = word_groups(list(d["pair_ids"]))
        P = [PC.nested(X, yy, G, s)[0] for s in PC.SEEDS]
        r["paper_probe_finetuned_nested"] = PC.summary(yy, np.mean(P, 0))["auc"]
        tok = np.load(os.path.join(feat, "coded_tokens.npy")).astype(np.float32)
        tg = np.load(os.path.join(feat, "coded_tgt.npy")).astype(np.float32)
        Xs = ((tok * tg[..., None]).sum(1) / np.maximum(tg.sum(1, keepdims=True), 1))[:, None, :]
        P = [PC.nested(Xs, yy, G, s)[0] for s in PC.SEEDS]
        r["cmcs_probe_same_features"] = PC.summary(yy, np.mean(P, 0))["auc"]
        r["n_no_target_tokens"] = int((tg.sum(1) == 0).sum())
        res[slug] = r
        print(slug, json.dumps({k: (v if not isinstance(v, dict) else {h: round(x["mean"], 3) for h, x in v.items()})
                                for k, v in r.items()}), flush=True)
    json.dump(res, open(os.path.join(OUT, "check_afrihate_probe.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
