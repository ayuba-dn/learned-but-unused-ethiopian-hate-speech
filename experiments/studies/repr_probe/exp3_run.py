"""Experiment 3 orchestration (multi-seed).

For each regime we train N_SEEDS independent runs (best-checkpoint selected on an
AfriHate val split, gradient-clipped) and aggregate, so the baseline-vs-multitask
comparison is robust to fine-tuning variance. For each trained model we:
  - re-probe the fine-tuned encoder (target-mean + CLS) on the HELD-OUT coded words
  - evaluate the HSD head on AfriHate test and on the held-out coded words
  - evaluate the context head's generalisation to unseen words
Saves per-seed detail + aggregates to exp3/results_<slug>.json.
Paths (env, optional): RP_EXP_DIR (results to <root>/exp3; default repr_probe/), RP_DATA_DIR (CMCS inputs).
"""
import json
import os

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score)

import exp2_categorize
import probe1
import exp3_train as TR
from exp3_data import coded_word_split, load_afrihate, split_examples

from config import EXP_DIR
OUT = os.path.join(EXP_DIR, "exp3")
ENC = {
    "afro-xlmr-base": "Davlan/afro-xlmr-base",
    "AfroXLMR-Social": "Tadesse/AfroXLMR-Social",
    "afriberta_large": "castorini/afriberta_large",
    "xlm-roberta-base": "xlm-roberta-base",
    "bert-base-multilingual-cased": "bert-base-multilingual-cased",
}
REGIMES = [
    ("baseline", "baseline", 0.0),
    ("multitask_l1", "multitask", 1.0),
    ("multitask_l3", "multitask", 3.0),
    ("context_only", "context_only", 1.0),
]
SEEDS = [int(s) for s in os.environ.get("E3_SEEDS", "42,1,7").split(",")]


def _m(y, p):
    return {"acc": round(accuracy_score(y, p), 4),
            "macro_f1": round(f1_score(y, p, average="macro", zero_division=0), 4),
            "macro_p": round(precision_score(y, p, average="macro", zero_division=0), 4),
            "macro_r": round(recall_score(y, p, average="macro", zero_division=0), 4),
            "toxic_r": round(recall_score(y, p, pos_label=1, zero_division=0), 4)}


def _probe(model, tok, test_ex, pooling):
    X, y, groups, *_ = TR.extract_alllayer(model, tok, test_ex, pooling)
    layers, best = probe1.layerwise(X, y, groups)
    bl = max(layers, key=lambda m: m["accuracy"])
    return bl["accuracy"]


def eval_model(model, tok, regime, coded_test, te_y, te_lname, te_ids, at_te, al_te, by_id, device):
    r = {"probe_tm": _probe(model, tok, coded_test, "target_mean"),
         "probe_cls": _probe(model, tok, coded_test, "cls")}
    if regime in ("multitask", "context_only"):
        c = TR.tok_coded(tok, coded_test)
        with torch.no_grad():
            model.eval()
            clog = model.forward_ctx(c["ids"].to(device), c["mask"].to(device), c["tgt"].to(device))
        r["ctx_head_test_acc"] = round(accuracy_score(te_y, clog.argmax(-1).cpu().numpy()), 4)
    if regime != "context_only":
        ap, _ = TR.hsd_predict(model, tok, at_te, device)
        r["afri_mf1"] = round(f1_score(np.array(al_te), ap, average="macro"), 4)
        cp, cprob = TR.hsd_predict(model, tok, [e["sentence"] for e in coded_test], device)
        fn = int(((te_y == 1) & (cp == 0)).sum())
        r["coded"] = {**_m(te_y, cp), "fn": fn, "fnr": round(fn / max(1, (te_y == 1).sum()), 4),
                      "pred": cp.tolist()}
        fig = [i for i in range(len(te_y)) if te_lname[i] == "figurative"]
        cats = {}
        for i in fig:
            cats.setdefault(by_id[te_ids[i]]["primary"], []).append(i)
        r["per_category"] = {cat: {"n": len(ix), "recall": round(float((cp[np.array(ix)] == 1).mean()), 3)}
                             for cat, ix in cats.items()}
    return r


def run(slug):
    device = TR._dev()
    print(f"\n######## Experiment 3 (multi-seed {SEEDS}): {slug} on {device} ########")
    tr_pairs, te_pairs, ex = coded_word_split()
    coded_train = split_examples(ex, tr_pairs)
    coded_test = split_examples(ex, te_pairs)
    te_y = np.array([e["label"] for e in coded_test])
    te_lname = [e["label_name"] for e in coded_test]
    te_ids = [e["id"] for e in coded_test]
    at_te, al_te = load_afrihate("test")
    _, by_id = exp2_categorize.build_categories()

    res = {"slug": slug, "seeds": SEEDS, "n_test_words": len(te_pairs), "n_test_sent": len(coded_test),
           "coded_test_labels": te_y.tolist(), "coded_test_ids": te_ids,
           "coded_test_label_names": te_lname, "regimes": {}}

    # pretrained reference (no training)
    model, tok = TR.train_regime(ENC[slug], "pretrained", coded_train, device=device)
    res["pretrained"] = {"probe_tm": _probe(model, tok, coded_test, "target_mean"),
                         "probe_cls": _probe(model, tok, coded_test, "cls")}
    del model
    print(f"  pretrained probe_tm={res['pretrained']['probe_tm']:.3f}", flush=True)

    for name, regime, lam in REGIMES:
        per_seed = []
        for sd in SEEDS:
            model, tok = TR.train_regime(ENC[slug], regime, coded_train, lam=lam, seed=sd, device=device)
            per_seed.append(eval_model(model, tok, regime, coded_test, te_y, te_lname, te_ids,
                                       at_te, al_te, by_id, device))
            del model
            if device == "mps":
                torch.mps.empty_cache()
            m = per_seed[-1]
            print(f"  {name} seed{sd}: probe_tm={m['probe_tm']:.3f} "
                  f"HSD={m.get('coded', {}).get('acc', float('nan'))} "
                  f"AfriHate={m.get('afri_mf1', float('nan'))}", flush=True)
        res["regimes"][name] = {"regime": regime, "lambda": lam, "per_seed": per_seed}

    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"results_{slug}.json"), "w"), ensure_ascii=False, indent=1)
    print("\nwrote", os.path.join(OUT, f"results_{slug}.json"))
    return res


if __name__ == "__main__":
    import sys
    for slug in (sys.argv[1:] or ["afro-xlmr-base"]):
        run(slug)
