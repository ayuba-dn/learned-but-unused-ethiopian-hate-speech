"""Collect per-step results into results/<version>/summary.json: the only file make_numbers.py reads for
experiment numbers. Each summary value states its rule, so the paper's wording can match it exactly."""
import json, os

RES = os.environ["PAPER_RESULTS"]
ph = json.load(open(os.path.join(RES, "out", "results.json")))
ext = json.load(open(os.path.join(RES, "out", "cmcs_external.json")))

rows = {}
for slug, m in ph["models"].items():
    rows[slug] = dict(kind="internal", probe=m["probe1_best_acc"], head=m["probe2_acc"])
for name, m in ext.items():
    rows[name] = dict(kind="external", probe=m["probe_acc"], head=m["head_acc"])
# the probe number is the nested layer choice (layer picked on inner folds of the training
# data, out/probe_controls.json), not the best layer on the test folds, which stays as probe_best.
pc = json.load(open(os.path.join(RES, "out", "probe_controls.json")))["cmcs_probe"]
nested = {v["slug"].removeprefix("ext_").lower(): v["nested"]["acc"] for v in pc.values()}
for k, r in rows.items():
    r["probe_best"] = r["probe"]
    r["probe"] = nested[k.lower()]
    r["gap"] = round(r["probe"] - r["head"], 4)

gaps = [r["gap"] for r in rows.values()]
summary = {
    "cmcs_n_sentences": ph["n"],
    "probe_head": {
        "per_model": rows,
        "n_models": len(rows),
        "n_probe_above_head": sum(g > 0 for g in gaps),          # rule: probe acc > head acc
        "gap_max": max(gaps), "gap_min": min(gaps),
        "probe_min": min(r["probe"] for r in rows.values()), "probe_max": max(r["probe"] for r in rows.values()),
        "head_min": min(r["head"] for r in rows.values()), "head_max": max(r["head"] for r in rows.values()),
    },
}
json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summary["probe_head"].items() if k != "per_model"}, indent=1))
