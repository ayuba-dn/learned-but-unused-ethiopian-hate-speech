"""Experiment 1b -- generic pretraining vs CPT on Ethiopian social media.

Same representation probe as Experiment 1, but comparing ENCODERS (MLM, no HSD
head) along a continued-pretraining ladder:

  generic multilingual (XLM-R)  ->  African MLM-adapted (AfroXLMR base)
      ->  + CPT on Ethiopian Telegram social media (dose 132k/631k/1.2M)
  with matched controls (neutral-register Telegram; cultural-wiki vs control-wiki)
  to isolate whether any gain comes from the SOCIAL/CULTURAL content itself.

Question: does CPT on Ethiopian social media make the literal/figurative
contextual distinction MORE linearly recoverable from the frozen representation
than generic pretraining does? (Probe 1 only -- these encoders have no head.)
"""
import json
import os

import numpy as np

import probe1
from config import CPT_LADDER, CPT_META, DATA_DIR, DEFAULT_STRATEGY, OUT_DIR
from features import compute_embeddings


def load_examples():
    return json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))


def run_ladder(ladder, out_name="cpt_results.json", base_slug="afroxlmr-raw",
               gen_slug="xlmr-generic", strategy=DEFAULT_STRATEGY):
    examples = load_examples()
    y = np.array([e["label"] for e in examples])
    groups = np.array([e["pair_id"] for e in examples])
    langs = np.array([e["language"] for e in examples])
    results = {"strategy": strategy, "n": len(examples), "models": {}}

    for slug, meta in ladder:
        print(f"\n=== {slug}  [{meta['group']}] ===  {meta['display']}")
        emb = compute_embeddings(slug, examples, strategy,
                                 model_path=meta["path"], with_head=False)
        X = emb["X"]
        layers, best = probe1.layerwise(X, y, groups)
        blayer = max(layers, key=lambda m: m["accuracy"])
        # mean over top-3 layers = a more stable estimate than the single argmax
        top3 = np.mean(sorted([m["accuracy"] for m in layers], reverse=True)[:3])
        # per-language best-layer accuracy
        pred = best["pred"]
        lang_acc = {lg: round(float((pred[langs == lg] == y[langs == lg]).mean()), 3)
                    for lg in sorted(set(langs.tolist()))}
        print(f"  best layer {blayer['layer']}  acc={blayer['accuracy']:.3f} "
              f"[{blayer['acc_lo']:.2f},{blayer['acc_hi']:.2f}]  top3={top3:.3f}  "
              f"macroF1={blayer['macro_f1']:.3f}  by-lang={lang_acc}")
        results["models"][slug] = {
            "group": meta["group"], "display": meta["display"],
            "layers": layers, "best_layer": blayer["layer"],
            "best_acc": blayer["accuracy"], "best_ci": [blayer["acc_lo"], blayer["acc_hi"]],
            "best_macro_f1": blayer["macro_f1"], "top3_acc": round(float(top3), 4),
            "lang_acc": lang_acc, "oof_pred": pred.tolist(),
        }

    # deltas vs a reference African base and vs generic
    base = results["models"].get(base_slug, {}).get("best_acc")
    gen = results["models"].get(gen_slug, {}).get("best_acc")
    results["ref"] = {"base_slug": base_slug, "gen_slug": gen_slug}
    for slug, r in results["models"].items():
        r["delta_vs_base"] = round(r["best_acc"] - base, 4) if base is not None else None
        r["delta_vs_generic"] = round(r["best_acc"] - gen, 4) if gen is not None else None

    json.dump(results, open(os.path.join(OUT_DIR, out_name), "w"),
              ensure_ascii=False, indent=1)
    _summary(results)
    return results


def run(strategy=DEFAULT_STRATEGY):
    """Original in-house CPT ladder (kept for reproducibility)."""
    return run_ladder(CPT_LADDER, "cpt_results.json",
                      base_slug="afroxlmr-raw", gen_slug="xlmr-generic", strategy=strategy)


def _summary(results):
    print("\n\n============== CPT LADDER: linear recoverability of literal/figurative ==============")
    print(f"{'condition':<40}{'group':<10}{'best':>7}{'layer':>6}{'top3':>7}{'mF1':>7}{'dGen':>7}{'dAfro':>7}")
    for slug, r in results["models"].items():
        print(f"{r['display'][:39]:<40}{r['group']:<10}{r['best_acc']:>7.3f}{r['best_layer']:>6}"
              f"{r['top3_acc']:>7.3f}{r['best_macro_f1']:>7.3f}"
              f"{(r['delta_vs_generic'] or 0):>+7.3f}{(r['delta_vs_base'] or 0):>+7.3f}")


if __name__ == "__main__":
    run()
