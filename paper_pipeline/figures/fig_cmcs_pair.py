"""Appendix figure: the CMCS pair formerly Figure 2(c) (v3), column width. From Figure 2 v3 (Section 5.2): v1 layout with legibility fixes only (text >= 7.5 pt, bold panel titles,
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

fig = plt.figure(figsize=(3.3, 1.75))
axe = fig.add_axes([0, 0, 1, 1]); axe.axis("off")
CMC = json.load(open(os.path.join(R, "census_cmcs.json")))
# one CMCS pair; the shared word is underlined in both sentences
TH = CMC["thresholds"]


def n_flagged(i):
    lang = CM[i]["language"]
    f = [p > TH[f"{mn}|{lang}"] for mn, d in SC.items() if f"{mn}|{lang}" in TH
         for ii, p in zip(d["ids"], d["p"]) if ii == i and p is not None]
    return sum(f), len(f)


hostile_am = [n_flagged(i)[0] for i in CM if CM[i]["language"] == "amharic" and str(CM[i]["label"]) == "1"]
assert n_flagged(PAIR + "_figurative")[0] == int(np.median(hostile_am)), "example is not the median"

axe.set_xlim(0, 1); axe.set_ylim(0, 1)


def underlined(x, yy, s, a, b, color, size=8.5):
    """Ge'ez sentence drawn as glyph outlines in a points-based box (identical in PDF and PNG, unaffected by
    the tight bounding box), with the shared word underlined."""
    path = lambda u: TextPath((0, 0), u, prop=GEEZ, size=size)
    full = path(s)
    ext = full.get_extents()
    da = DrawingArea(ext.x1 + 1, size + 2, 0, 0)
    da.add_artist(PathPatch(full, fc="black", ec="none", lw=0))
    x1 = path(s[:b]).get_extents().x1
    da.add_artist(Line2D([x1 - path(s[a:b]).get_extents().width, x1], [-2.2, -2.2], color=color, lw=0.9))
    axe.add_artist(AnnotationBbox(da, (x, yy), xycoords="data", box_alignment=(0, 0), frameon=False, pad=0))


word = CM[PAIR + "_literal"]["target_word"]
blocks = ((0.86, PAIR + "_literal", "literal", "0.3", "Today's fine drizzle seemed light, but\nit soaked me completely."),
          (0.31, PAIR + "_figurative", "hateful", HOSTILE, "The whole neighbourhood is nothing\nbut empty smoke."))
for yy, i, role, col, gloss in blocks:
    e = CM[i]
    k, n = n_flagged(i)
    axe.text(0.02, yy + 0.09, role, fontsize=FS_SMALL, color=col, va="baseline", weight="bold")
    underlined(0.02, yy, e["sentence"].replace("::", "።"), int(e["char_start"]), int(e["char_end"]), col)
    axe.text(0.02, yy - 0.08, f"‘{gloss}’", fontsize=FS_SMALL, style="italic", color="0.25", va="top",
             linespacing=1.1)
    axe.text(0.02, yy - 0.27, f"flagged by {k} of {n} Amharic classifiers", fontsize=FS_SMALL, color=col if role == "hateful" else "0.2", va="top")
    print(i, k, n)
save(fig, "fig_cmcs_pair")
print("saved; median hostile Amharic flagged =", int(np.median(hostile_am)))
