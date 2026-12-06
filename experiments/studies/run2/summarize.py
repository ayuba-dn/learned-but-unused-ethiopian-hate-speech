"""Summarise Run 2 against the success rule. Leave-one-family-out folds only (the real test);
'within' printed for reference. Per body and arm: macro over held-out cells of relative change in benign flag rate
(all benign; benign naming a group) vs B, recall change (points), number of cells whose 95% CI of the flag change
is below 0, AfriHate hold-half AUC change. Writes out/summary.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
# Output folder: results/<release>/run2 when run by paper_pipeline/run_paper.py (PAPER_RESULTS), else ./out
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "run2") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
os.makedirs(OUTDIR, exist_ok=True)
BODIES = ["AfroXLMR-Social", "afro-xlmr-base", "mbert", "textdetox-xlmr-large"]
ARMS = ["D", "R", "P", "M", "MP", "Ms"]
S = {}
for kind in ("lodo", "within"):
    print(f"\n######## {kind}")
    for b in BODIES:
        r = json.load(open(os.path.join(OUTDIR, f"{b}.json")))
        cells = [(f, c, v) for f, d in r["folds"].items() if f.startswith(kind) for c, v in d.items()]
        auc = {h: np.mean([r["afri_hold_auc"][f][h] for f in r["afri_hold_auc"] if f.startswith(kind)]) for h in ("B", "P", "M", "MP", "Ms")}
        print(f"--- {b} ({len(cells)} held-out cells)")
        for h in ARMS:
            rel = lambda k: np.nanmean([(v["point"][h][k] - v["point"]["B"][k]) / v["point"]["B"][k] for _, _, v in cells if v["point"]["B"][k] > 0])
            rb, rn = rel("flag_benign"), rel("flag_benign_named")
            drec = np.nanmean([v["point"][h]["recall"] - v["point"]["B"]["recall"] for _, _, v in cells])
            sig = sum(v["ci_vs_B"][h]["d_flag_benign"][1] < 0 for _, _, v in cells)
            sign = sum(v["ci_vs_B"][h]["d_flag_benign_named"][1] < 0 for _, _, v in cells)
            dauc = auc.get(h, auc["B"]) - auc["B"]
            ok = rb <= -0.25 and rn <= -0.25 and drec >= -0.02 and dauc >= -0.01
            S[f"{kind}|{b}|{h}"] = dict(rel_flag_benign=rb, rel_flag_named=rn, d_recall=drec, cells_sig=sig, cells_sig_named=sign, d_auc=dauc, meets=ok)
            print(f"  {h:3} benign flags {rb:+.0%} (sig {sig}/{len(cells)}) | named {rn:+.0%} (sig {sign}) | recall {drec:+.3f} | AfriHate AUC {dauc:+.3f} {'MEETS' if ok else ''}")
json.dump(S, open(os.path.join(OUTDIR, "summary.json"), "w"), indent=1, default=float)
