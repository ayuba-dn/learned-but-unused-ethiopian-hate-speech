import os
MPLSTYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../paper_pipeline/figures/paper.mplstyle")
"""Figure for Section 5.4: flag rate on benign posts that name a group when the threshold is set on n labelled posts
of the unseen dataset (10% false positives on the benign posts in the draw), baseline head (B, AfriHate only) vs
the head retrained on the other public datasets with the group-name correction (MP); one panel per frozen body,
macro over held-out datasets; bars = mean of the per-dataset 2.5-97.5 percentile ranges over 300 draws; 'all' =
threshold set on the whole dataset. Recall change of MP vs B at n = 100 in each panel.
Writes <PAPER_FIGS or ./out>/fig_fix.pdf (+png) and, on pipeline runs, ecaf_paper_v2/figs/fig_fix.pdf."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.style.use(MPLSTYLE)
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = (os.path.join(os.environ["PAPER_RESULTS"], "run2") if os.environ.get("PAPER_RESULTS")
          else os.path.join(HERE, "out"))
OUT = os.path.join(os.environ.get("PAPER_FIGS") or os.path.join(HERE, "out"), "fig_fix")
C = json.load(open(os.path.join(OUTDIR, "calibration.json")))
BODIES = [("AfroXLMR-Social", "AfroXLMR-Social"), ("afro-xlmr-base", "AfroXLMR-base"), ("mbert", "mBERT"),
          ("textdetox-xlmr-large", "textdetox XLM-R large")]
SIZES = ["50", "100", "200", "500"]
fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.9), sharey=True)
for ax, (b, name) in zip(axes, BODIES):
    ks = [k for k in C if k.startswith(b + "|")]
    x = np.arange(len(SIZES) + 1)
    for h, kw, dx in (("B", dict(color="#000000", mfc="white", marker="s"), -0.08),
                      ("MP", dict(color="#0072B2", marker="o"), 0.08)):
        m = [100 * np.mean([C[k][n][h]["flag_named"][0] for k in ks]) for n in SIZES]
        lo = [100 * np.mean([C[k][n][h]["flag_named"][1] for k in ks]) for n in SIZES]
        hi = [100 * np.mean([C[k][n][h]["flag_named"][2] for k in ks]) for n in SIZES]
        full = 100 * np.mean([C[k]["full"][h]["flag_named"] for k in ks])
        ax.errorbar(x[:-1] + dx, m, yerr=[np.subtract(m, lo), np.subtract(hi, m)], ms=3, lw=0.8, capsize=0,
                    label="baseline head" if h == "B" else "retrained head", **kw)
        ax.plot(x[-1] + dx, full, ls="none", ms=3, **kw)
    dr = 100 * np.mean([C[k]["100"]["MP"]["recall"][0] - C[k]["100"]["B"]["recall"][0] for k in ks])
    ax.axhline(10, color="0.5", lw=0.6, ls="--")
    ax.set_xticks(x); ax.set_xticklabels(SIZES + ["all"])
    ax.set_title(name, fontsize=7.5)
    ax.text(0.97, 0.95, f"recall {dr:+.1f} points at n = 100", transform=ax.transAxes, ha="right", va="top", fontsize=6.5)
    ax.set_xlabel("labelled target posts")
axes[0].set_ylabel("Benign group mentions\nflagged (%)")
axes[0].set_ylim(0, None)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06), handletextpad=0.2)
fig.tight_layout(w_pad=0.6)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)
if os.environ.get("PAPER_RESULTS"):
    fig.savefig(os.path.join(os.environ.get("PAPER_DIR", "paper"), "figs", "fig_fix.pdf"))
print("wrote", OUT)
