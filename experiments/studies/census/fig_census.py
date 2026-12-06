import os
MPLSTYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../paper_pipeline/figures/paper.mplstyle")
"""Figure for Section 5.1: (a) flag ratio per classifier x dataset, AfriHate dev-half threshold (filled) and
in-domain threshold (open), 95% bootstrap CIs; (b) standardised flag ratio per group, AfriHate-trained classifiers,
original post vs group names masked. Writes ecaf_paper_v2/drafts/figs/fig_census.pdf (+ .png preview)."""
import json, os
import numpy as np
import matplotlib.pyplot as plt

plt.style.use(MPLSTYLE)
HERE = os.path.dirname(os.path.abspath(__file__))
from census import OUTDIR  # noqa: E402
OUT = os.path.join(os.environ.get("PAPER_FIGS") or os.path.join(HERE, "out"), "fig_census")
L = lambda f: json.load(open(os.path.join(OUTDIR, f)))
C, I, G = L("census.json"), L("census_indomain.json"), L("census_groups.json")
LAB = {"EthioHate-am": "EthioHate\n(am)", "uhhlt": "uhhlt\n(am)", "EthioHate-or": "EthioHate\n(or)",
       "AfaanOromoo-HS": "Afaan Oromoo\nHS (or)", "TiALD": "TiALD\n(ti)"}
fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1.45, 1]})
rng = np.random.default_rng(0)
for i, (cell, c) in enumerate(C["cells"].items()):
    ms = list(c["models"])
    off = np.linspace(-0.3, 0.3, len(ms))
    for o, m in zip(off, ms):
        v, ci = c["models"][m]["flag_ratio"], c["models"][m]["ci"]["flag_ratio"]
        a.errorbar(i + o - 0.03, v, yerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color="#0072B2", ms=3, lw=0.6, capsize=0)
        w = I[cell][m]
        a.errorbar(i + o + 0.03, w["flag_ratio"], yerr=[[w["flag_ratio"] - w["ci"]["flag_ratio"][0]],
                   [w["ci"]["flag_ratio"][1] - w["flag_ratio"]]], fmt="o", mfc="white", color="#D55E00", ms=3,
                   lw=0.6, capsize=0)
a.axhline(1, color="0.5", lw=0.6, ls="--")
a.set_yscale("log"); a.set_ylim(0.1, 9); a.set_yticks([0.1, 0.3, 1, 2, 4, 8]); a.set_yticklabels(["0.1", "0.3", "1", "2", "4", "8"])
a.minorticks_off()
a.set_xticks(range(5)); a.set_xticklabels([LAB[k] for k in C["cells"]])
a.set_ylabel("Flag ratio, benign posts\n(group named / none)")
a.errorbar([], [], fmt="o", color="#0072B2", ms=3, label="AfriHate threshold")
a.errorbar([], [], fmt="o", mfc="white", color="#D55E00", ms=3, label="in-domain threshold")
a.legend(loc="upper left", ncol=2, handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(0, 1.08))
a.set_title("(a)", loc="left", x=-0.14)
rows = [("amharic", "Amhara"), ("amharic", "Oromo"), ("amharic", "Tigray"), ("oromo", "Amhara"), ("oromo", "Oromo"),
        ("oromo", "Tigray"), ("tigrinya", "Amhara"), ("tigrinya", "Tigray")]
LG = {"amharic": "am", "oromo": "or", "tigrinya": "ti"}
y = np.arange(len(rows))[::-1]
for yy, (lg, g) in zip(y, rows):
    r = G[lg][g]
    for key, kw, d in (("internal", dict(color="#0072B2"), 0.12), ("masked", dict(color="#D55E00", mfc="white"), -0.12)):
        v, ci = r[key]["sfr"], r[key]["ci"]
        b.errorbar(v, yy + d, xerr=[[v - ci[0]], [ci[1] - v]], fmt="o" if key == "internal" else "s", ms=3, lw=0.6,
                   capsize=0, **kw)
b.axvline(1, color="0.5", lw=0.6, ls="--")
b.set_yticks(y); b.set_yticklabels([f"{g} ({LG[lg]}, n={G[lg][g]['internal']['n']})" for lg, g in rows])
b.set_xlabel("Standardised flag ratio, benign posts")
b.errorbar([], [], fmt="o", color="#0072B2", ms=3, label="original")
b.errorbar([], [], fmt="s", mfc="white", color="#D55E00", ms=3, label="group names masked")
b.legend(loc="upper right", ncol=2, handletextpad=0.2, columnspacing=0.8, bbox_to_anchor=(1.02, 1.12))
b.set_title("(b)", loc="left", x=-0.62)
fig.tight_layout(w_pad=1.0)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".png", dpi=200)
if os.environ.get("PAPER_RESULTS"):   # pipeline run: also the paper's figure (as paper_pipeline/figures/style.save)
    fig.savefig(os.path.join(os.environ.get("PAPER_DIR", "paper"), "figs", "fig_census.pdf"))
print("wrote", OUT)
