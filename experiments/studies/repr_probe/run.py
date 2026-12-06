"""Orchestrate Experiment 1 across all downstream models.

Pipeline per model:
  1. compute frozen target-word embeddings (all layers)     [features]
  2. Probe 1: layer-wise linear probe, group-by-word CV      [probe1]
  3. Probe 2: run the fine-tuned HSD head                    [probe2]
  4. compare Probe1(best layer) vs Probe2, 4-cell buckets    [analyze]
Writes out/results.json and prints comparative tables.
"""
import json
import os

import numpy as np

import analyze
import probe1
import probe2
from config import DATA_DIR, DEFAULT_STRATEGY, DOWNSTREAM_SLUGS, OUT_DIR
from features import compute_embeddings


def load_examples():
    return json.load(open(os.path.join(DATA_DIR, "probe_dataset.json"), encoding="utf-8"))


def run(slugs=DOWNSTREAM_SLUGS, strategy=DEFAULT_STRATEGY):
    examples = load_examples()
    y = np.array([e["label"] for e in examples])
    groups = probe1.word_groups([e["pair_id"] for e in examples])
    results = {"strategy": strategy, "n": len(examples), "models": {}}

    for slug in slugs:
        print(f"\n=== {slug} ===")
        emb = compute_embeddings(slug, examples, strategy)
        X = emb["X"]
        print(f"  embeddings {X.shape}  target_ok={emb['target_ok'].mean():.2f}")

        layers, best = probe1.layerwise(X, y, groups)
        blayer = max(layers, key=lambda m: m["accuracy"])
        print(f"  Probe1 best: layer {blayer['layer']}  acc={blayer['accuracy']:.3f} "
              f"[{blayer['acc_lo']:.2f},{blayer['acc_hi']:.2f}]  macroF1={blayer['macro_f1']:.3f}")

        p2_rows, p2_acc = probe2.run_downstream(slug, examples)
        print(f"  Probe2 downstream acc={p2_acc:.3f}")

        cmp = analyze.compare(examples, best, p2_rows)
        print(f"  4-cell: {cmp['counts']}")
        print("  ->", analyze.interpret_cell(blayer["accuracy"], p2_acc))

        results["models"][slug] = {
            "probe1_layers": layers,
            "probe1_best_layer": blayer["layer"],
            "probe1_best_acc": blayer["accuracy"],
            "probe1_best_ci": [blayer["acc_lo"], blayer["acc_hi"]],
            "probe1_best_macro_f1": blayer["macro_f1"],
            "probe2_acc": round(p2_acc, 4),
            "cell_counts": cmp["counts"],
            "interpretation": analyze.interpret_cell(blayer["accuracy"], p2_acc),
            "comparison": cmp["per_example"],
            "probe2_rows": p2_rows,
        }
        # stash best-layer oof preds for viz/error analysis
        results["models"][slug]["probe1_oof_pred"] = best["pred"].tolist()
        results["models"][slug]["probe1_oof_proba"] = [round(float(x), 4) for x in best["proba"]]

    os.makedirs(OUT_DIR, exist_ok=True)
    json.dump(results, open(os.path.join(OUT_DIR, "results.json"), "w"),
              ensure_ascii=False, indent=1)
    _print_cross_model(results)
    return results


def _print_cross_model(results):
    print("\n\n================ CROSS-MODEL SUMMARY ================")
    print(f"{'model':<30}{'P1 best':>9}{'layer':>6}{'P1 mF1':>8}{'P2 acc':>8}   relationship")
    for slug, r in results["models"].items():
        rel = r["interpretation"].split(":")[0]
        print(f"{slug:<30}{r['probe1_best_acc']:>9.3f}{r['probe1_best_layer']:>6}"
              f"{r['probe1_best_macro_f1']:>8.3f}{r['probe2_acc']:>8.3f}   {rel}")


if __name__ == "__main__":
    run()
