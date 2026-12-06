"""Figure 2 v5 (Section 5.2): panels (a) and (b) of v4 only, at full width; the real posts of v4(c) are a
separate column figure (fig_benign_posts.py). v4 notes: v3 with panel (c) replaced by three real Amharic EthioHate posts that are
benign by the original label, name a group and are flagged by >= 9 of the 10 classifiers scored on the
dataset (selection and counts as in fig_overflag_examples.py, which asserts them; the CMCS pair moved to
the appendix, fig_cmcs_pair.py).
v3 notes: v1 layout with legibility fixes only (text >= 7.5 pt, bold panel titles,
row-group headers, "worse" arrows on the axes). v1 and v2 are kept for comparison.
Original notes: Two dot panels with one row per classifier, then one CMCS pair.
In both panels the filled marker is the error condition and higher is worse.
(a) Amharic EthioHate: share of benign posts flagged, naming an ethnic group vs naming none (census.json).
(b) share of toxic items missed: toxic-labelled public posts (mean over the classifier's datasets) vs hostile
    CMCS sentences, all three languages (census_cmcs.json). All at the AfriHate dev-half thresholds.
(c) CMCS pair 174 (Amharic; the hostile sentence targets a neighbourhood). Chosen as typical: its hostile
    sentence is flagged by the median number of Amharic classifiers (asserted below)."""
import json, os, sys
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.textpath import TextPath
from matplotlib.offsetbox import DrawingArea, AnnotationBbox
from style import plt, BENIGN, HOSTILE, FULL_W, save
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import release  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results", release()["release"], "census")
CEN = json.load(open(os.path.join(R, "census.json")))
CMC = json.load(open(os.path.join(R, "census_cmcs.json")))
SC = json.load(open(os.path.join(R, "census_cmcs_scores.json")))
CM = {e["id"]: e for e in json.load(open(os.path.join(HERE, "data", "cmcs", "cmcs-20261113-ad49d41f",
                                                       "probe_dataset.json")))}
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "NotoSansEthiopic-Regular.ttf")
GEEZ = fm.FontProperties(fname=FONT, size=8.5)
PAIR = "174"
FS, FS_SMALL, FT = 8, 7.5, 8.5
MS = 4.6

ROWS = [("mBERT", "mBERT"), ("XLM-R base", "XLM-R base"), ("Glot500", "Glot500"), ("AfriBERTa", "AfriBERTa"),
        ("AfroXLMR base", "AfroXLMR base"), ("AfroXLMR-Social", "AfroXLMR-Social"),
        ("uhhlt (ext)", "uhhlt"), ("TiRoBERTa (ext)", "TiRoBERTa"), ("textdetox Glot500 (ext)", "textdetox Glot500"),
        ("textdetox XLM-R-L (ext)", "textdetox XLM-R-L"), ("mmBERT (ext)", "mmBERT")]
y = np.arange(len(ROWS))[::-1].astype(float)
y[:6] += 1.3  # room for the group headers
DIV = y[6] + 1.15
HDR = ((y[0] + 1.0, "Our AfriHate fine-tunes"), (y[6] + 1.0, "Public classifiers"))

fig = plt.figure(figsize=(FULL_W, 2.2))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.06, left=0.165, right=0.995, top=0.79,
                      bottom=0.16)
axa, axb = (fig.add_subplot(gs[i]) for i in range(2))


def pair(ax, yy, lo, hi, ci_lo, ci_hi, col):
    ax.plot([lo, hi], [yy, yy], color="0.78", lw=1.0, zorder=1)
    for ci, c in ((ci_lo, "0.35"), (ci_hi, col)):
        ax.plot(ci, [yy, yy], color=c, lw=1.6, solid_capstyle="butt", zorder=2)
    ax.plot(lo, yy, "o", mfc="white", mec="0.25", ms=MS, mew=0.9, zorder=3)
    ax.plot(hi, yy, "o", color=col, ms=MS, zorder=3)


pct = lambda v: [100 * x for x in v]

# (a) benign posts in Amharic EthioHate: flagged
cell = CEN["cells"]["EthioHate-am"]["models"]
for (k, _), yy in zip(ROWS, y):
    if k not in cell:
        axa.text(2, yy, "not scored in Amharic", fontsize=FS_SMALL, color="0.3", va="center", style="italic")
        continue
    m, c = cell[k], cell[k]["ci"]
    pair(axa, yy, 100 * m["flag_benign_none"], 100 * m["flag_benign_named"], pct(c["flag_benign_none"]),
         pct(c["flag_benign_named"]), BENIGN)

# (b) toxic items missed: public posts vs hostile CMCS sentences
for (k, _), yy in zip(ROWS, y):
    cells = [cc["models"][k] for cc in CEN["cells"].values() if k in cc["models"]]
    q = CMC["models"][k]
    miss_c, ci_c = 1 - q["recall"], [1 - q["ci"]["recall"][1], 1 - q["ci"]["recall"][0]]
    if not cells:
        axb.plot(pct(ci_c), [yy, yy], color=HOSTILE, lw=1.6, solid_capstyle="butt")
        axb.plot(100 * miss_c, yy, "o", color=HOSTILE, ms=MS)
        axb.text(2, yy, "not scored on\npublic posts", fontsize=FS_SMALL, color="0.3", va="center",
                 style="italic", linespacing=1.0)
        continue
    miss_r = np.mean([x["miss"] for x in cells])
    ci_r = [np.mean([x["ci"]["miss"][0] for x in cells]), np.mean([x["ci"]["miss"][1] for x in cells])]
    pair(axb, yy, 100 * miss_r, 100 * miss_c, pct(ci_r), pct(ci_c), HOSTILE)

for ax in (axa, axb):
    ax.set_xlim(-1.5, 101.5); ax.set_ylim(-0.6, y.max() + 1.5)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="both", labelsize=FS, length=2)
    ax.tick_params(axis="y", length=0)
    ax.axhline(DIV, color="0.85", lw=0.6)
    ax.grid(axis="x", color="0.93", lw=0.5); ax.set_axisbelow(True)
axa.set_yticks(y, [n for _, n in ROWS], fontsize=FS_SMALL)
axb.set_yticks(y, [""] * len(ROWS))
for yy, t in HDR:
    axa.text(-0.02, yy, t, transform=axa.get_yaxis_transform(), ha="right", va="center", fontsize=FS_SMALL,
             weight="bold", color="0.15")
axa.set_xlabel("benign posts flagged (%)   worse →", fontsize=FS, labelpad=2)
axb.set_xlabel("toxic items missed (%)   worse →", fontsize=FS, labelpad=2)

# panel titles, and keys directly under them (filled = the error condition in both panels)
TY, KY = 1.15, 1.06
axa.text(0, TY, "(a) Benign posts, Amharic", fontsize=FT, weight="bold", transform=axa.transAxes)
axb.text(0, TY, "(b) Toxic items, 3 languages", fontsize=FT, weight="bold", transform=axb.transAxes)

open_h = Line2D([], [], marker="o", ls="", mfc="white", mec="0.25", ms=MS, mew=0.9)
for ax, h, labs in ((axa, Line2D([], [], marker="o", ls="", color=BENIGN, ms=MS), ("names no group", "names a group")),
                    (axb, Line2D([], [], marker="o", ls="", color=HOSTILE, ms=MS), ("public posts", "CMCS hateful"))):
    ax.legend([open_h, h], labs, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, KY - 0.06), frameon=False,
              fontsize=FS_SMALL, handletextpad=0.2, columnspacing=1.0, borderaxespad=0, handlelength=1.0)

save(fig, "fig1_teaser_v5")
