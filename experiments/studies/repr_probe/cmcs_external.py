"""Extend the CMCS (coded literal-vs-figurative) diagnosis to the 5 external
public HSD models, so the figurative diagnosis matches the identity one at 12
models (7 internal + 5 external-validity).

Probe-1 (representation): frozen encoder features via repr_probe.compute_embeddings
with model_path=<external hub id>, group-by-word CV -> best-layer accuracy.
Probe-2 (head): the model's OWN deployed head, calibrated per language, via
fp_icb.icb_eval.run_external. Head-correct = pred(toxic) matches the coded label
(figurative=1, literal=0), over examples in languages the model calibrates for.

Externals are marked as external-validity (dagger) -- the controlled head-bottleneck
claim rests on the 7 internal models; these test whether it also holds in deployed
third-party systems.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "fp_icb"))

import dataset as D
import features as F
import probe1 as P1
import icb_eval as E  # EXTERNAL, run_external, CAL

from config import OUT_DIR  # noqa: E402  (RP_OUT_DIR override for CMCS v2)
OUT = os.path.join(OUT_DIR, "cmcs_external.json")
EXT_SLUG = {  # hub id -> short display name (matches identity figure)
    "uhhlt/amharic-hate-speech": "uhhlt-Amharic-HSD",
    "fgaim/tiroberta-abusiveness-detection": "TiRoBERTa-abuse",
    "textdetox/glot500-toxicity-classifier": "textdetox-glot500",
    "textdetox/xlmr-large-toxicity-classifier-v2": "textdetox-xlmr-large",
    "GhadeerALbadani/mmbert-Multilingual_detection_of_hate_speech": "mmBERT-multiling",
}


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    examples = D.build(statuses=None)
    if isinstance(examples, tuple):
        examples = examples[0]
    print(f"CMCS: {len(examples)} examples ({len(examples)//2} pairs) on {device}", flush=True)

    # run_external expects rows with text/language/label
    data = [{"text": e["sentence"], "language": e["language"],
             "label": e["label_name"], "id": e["id"]} for e in examples]
    y = np.array([e["label"] for e in examples])          # 0 literal / 1 figurative

    results = {}
    for hub_id, name in EXT_SLUG.items():
        slug = "ext_" + name
        print(f"\n=== {name} ===", flush=True)
        rec = {"hub_id": hub_id, "name": name}

        # ---- Probe 1: frozen representation, on the languages the classifier is built for ----
        # (probe and head are scored on the same examples, E.EXT_LANGS)
        try:
            emb = F.compute_embeddings(slug, examples, strategy="target_mean",
                                       model_path=hub_id, with_head=False, cache=True)
            ok = np.array([e["language"] in E.EXT_LANGS.get(hub_id, list(E.CAL)) for e in examples])
            X, groups = emb["X"][ok], P1.word_groups(np.asarray(emb["pair_ids"]))[ok]
            layers, best = P1.layerwise(X, y[ok], groups)
            rec["n_probe"] = int(ok.sum())
            rec["probe_acc"] = round(float(best["accuracy"]), 4)
            rec["probe_best_layer"] = int(best["layer"])
            rec["target_ok"] = round(float(np.asarray(emb["target_ok"])[ok].mean()), 3)
            print(f"  probe1 best acc={rec['probe_acc']} @L{best} "
                  f"(target_ok={rec['target_ok']})", flush=True)
        except Exception as ex:
            rec["probe_error"] = str(ex)[:200]
            print(f"  PROBE1 FAIL: {rec['probe_error']}", flush=True)

        # ---- Probe 2: deployed head (calibrated) ----
        try:
            preds, ptox, margins, mask, cov = E.run_external(hub_id, data, device)
            preds = np.array(preds); mask = np.array(mask, dtype=bool)
            correct = (preds == y)
            n_cov = int(mask.sum())
            rec["head_acc"] = round(float(correct[mask].mean()), 4) if n_cov else None
            rec["n_head"] = n_cov
            rec["langs_ok"] = [lg for lg, ok in cov.items() if ok]
            # by contextual class among covered
            for cls, lbl in [(0, "literal"), (1, "figurative")]:
                m = mask & (y == cls)
                rec[f"head_acc_{lbl}"] = round(float(correct[m].mean()), 4) if m.sum() else None
            print(f"  head acc={rec['head_acc']} on n={n_cov} "
                  f"langs={rec['langs_ok']}  (lit={rec.get('head_acc_literal')}, "
                  f"fig={rec.get('head_acc_figurative')})", flush=True)
        except Exception as ex:
            rec["head_error"] = str(ex)[:200]
            print(f"  HEAD FAIL: {rec['head_error']}", flush=True)

        if rec.get("probe_acc") is not None and rec.get("head_acc") is not None:
            rec["gap"] = round(rec["probe_acc"] - rec["head_acc"], 4)
        results[name] = rec

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(results, open(OUT, "w"), indent=2, ensure_ascii=False)
    print(f"\nsaved {OUT}", flush=True)
    print("\nSUMMARY (probe / head / gap):")
    for n, r in results.items():
        print(f"  {n:22} {r.get('probe_acc')}  {r.get('head_acc')}  {r.get('gap')}  "
              f"n={r.get('n_head')} {r.get('langs_ok')}")


if __name__ == "__main__":
    main()
