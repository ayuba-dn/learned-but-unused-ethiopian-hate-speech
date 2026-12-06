"""Figure 1 v4 (teaser, Introduction): v1's input-to-output flow, with both context errors and the fix.
Inputs: a benign Amharic ICB sentence that names a group (blue) and a hateful CMCS sentence in Afaan Oromoo
(orange; flagged by the median number of Afaan Oromoo classifiers, asserted below). Both pass through one
frozen encoder to two readouts. The linear probe separates both contrast sets; the deployed head shows the
two failure modes as rates: benign posts naming a group flagged (Amharic EthioHate, mean over classifiers)
and hateful CMCS sentences missed. The dashed box is the fix (Section 5.4). Every number is read from
numbers.tex or the census files. v1-v3 are kept for comparison. Minimum text size 7.5 pt at printed width."""
import json, os, re, sys
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from style import plt, HOSTILE, BENIGN, PROBE, HEAD, FULL_W, PAPER, save
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import release  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, "results", release()["release"], "census")
mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(PAPER, "numbers.tex")).read()))
KEYS = ["Mbert", "Xlmr", "Glot", "Afriberta", "Afrobase", "Social", "Uhhlt", "Tiroberta", "DetoxGlot", "DetoxXlmr", "Mmbert"]
assert int(mac["whModels"]) == len(KEYS)
AUC = {s: tuple(float(np.mean([float(mac[f"wh{s}{k}{m}"]) for m in KEYS])) for k in ("Probe", "Head"))
       for s in ("Icb", "Cmcs")}

# hateful example: CMCS pair 282, flagged by the median number of Afaan Oromoo classifiers
CMC = json.load(open(os.path.join(R, "census_cmcs.json")))
SC = json.load(open(os.path.join(R, "census_cmcs_scores.json")))
CM = {e["id"]: e for e in json.load(open(os.path.join(HERE, "data", "cmcs", "cmcs-20261113-ad49d41f",
                                                       "probe_dataset.json")))}
TH = CMC["thresholds"]


def n_flagged(i):
    lang = CM[i]["language"]
    f = [p > TH[f"{mn}|{lang}"] for mn, d in SC.items() if f"{mn}|{lang}" in TH
         for ii, p in zip(d["ids"], d["p"]) if ii == i and p is not None]
    return sum(f), len(f)


HAT = CM["282_figurative"]
kh, nh = n_flagged(HAT["id"])
assert kh == int(np.median([n_flagged(i)[0] for i in CM
                            if CM[i]["language"] == HAT["language"] and str(CM[i]["label"]) == "1"]))
# benign example: an ICB sentence (benign, names a group), shown as an example of the input type only
ICB = {e["id"]: e for e in json.load(open(os.path.join(HERE, "data", "icb", "icb-20261113-f80eedb2", "icb.json")))}
BEN = ICB["icb_00000"]
assert BEN["label"] == "benign" and BEN["identity"] == "Oromo" and "ኦሮሞ" in BEN["text"]

FS, FSS = 8.5, 7.5
ETH = "Kefa III"
fig = plt.figure(figsize=(FULL_W, 1.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 24); ax.axis("off")
REN = fig.canvas.get_renderer(); INV = ax.transData.inverted()


def xend(t):
    return INV.transform(t.get_window_extent(renderer=REN).get_points())[1, 0]


def rich(x, y, parts, size=FS):
    """parts: list of (text, colour, bold, family). Returns the x where the line ends."""
    for s, col, bold, fam in parts:
        kw = {"family": fam} if fam else {}
        t = ax.text(x, y, s, fontsize=size, va="baseline", color=col, weight="bold" if bold else "normal", **kw)
        x = xend(t)
    return x


def box(x, y, w, h, ec="0.3", fc="white", lw=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5", ec=ec, fc=fc, lw=lw,
                                ls=ls, mutation_aspect=0.3))


def arrow(x0, y0, x1, y1, col="0.3", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=col,
                                 shrinkA=0, shrinkB=0, linestyle=ls))


# ---- inputs --------------------------------------------------------------------------------
# benign sentence that names a group
ax.text(0.3, 19.2, "benign, names a group", fontsize=FSS, color=BENIGN, weight="bold", va="baseline")
s = BEN["text"]; a = s.index("ኦሮሞ"); b = a + len("ኦሮሞ")
rich(0.3, 16.2, [(s[:a], "0.1", False, ETH), (s[a:b], BENIGN, True, ETH), (s[b:], "0.1", False, ETH)], size=FSS)
ax.text(0.3, 13.6, f"‘{BEN['gloss']}’", fontsize=FSS, style="italic", color="0.3", va="baseline")
# hateful sentence without a hateful word
ax.text(0.3, 8.9, "implicit hate", fontsize=FSS, color=HOSTILE, weight="bold", va="baseline")
hs = HAT["sentence"]; a, b = int(HAT["char_start"]), int(HAT["char_end"])
while a > 0 and hs[a - 1] != " ": a -= 1
while b < len(hs) and hs[b] not in " .": b += 1
rich(0.3, 6.0, [(hs[:a], "0.1", False, None), (hs[a:b], HOSTILE, True, None), (hs[b:], "0.1", False, None)])
ax.text(0.3, 3.5, "‘These people are cattle.’", fontsize=FSS, style="italic", color="0.3", va="baseline")

# ---- encoder ---------------------------------------------------------------------------------
box(29.5, 7.5, 7.5, 8.5, fc="#EFEFEF")
ax.text(33.25, 12.6, "Encoder", fontsize=FS, weight="bold", ha="center", va="center")
ax.text(33.25, 10.3, "frozen", fontsize=FSS, ha="center", va="center", color="0.3")
arrow(26.8, 16.5, 29.5, 13.4, BENIGN); arrow(26.8, 7.0, 29.5, 10.1, HOSTILE)

# ---- readouts --------------------------------------------------------------------------------
for yy, name, sub, col in ((15.6, "Linear probe", "few hundred\ncontrast items", PROBE),
                           (1.4, "Deployed head", "trained on\nAfriHate", HEAD)):
    box(40.0, yy, 11.0, 7.0, ec=col, lw=1.0)
    ax.text(45.5, yy + 5.2, name, fontsize=FS, weight="bold", ha="center", va="center", color=col)
    ax.text(45.5, yy + 2.3, sub, fontsize=FSS, ha="center", va="center", color="0.3", linespacing=1.0)
arrow(37.0, 14.0, 40.0, 19.1, PROBE); arrow(37.0, 9.5, 40.0, 4.9, HEAD)

# ---- outputs ---------------------------------------------------------------------------------
X = 54.5
arrow(51.0, 19.1, X - 0.6, 19.1, PROBE)
ax.text(X, 21.2, "separates both", fontsize=FS, color=PROBE, va="center")
ax.text(X, 18.4, f"AUC  ICB {AUC['Icb'][0]:.2f}   CMCS {AUC['Cmcs'][0]:.2f}", fontsize=FSS, color=PROBE,
        va="center")
arrow(51.0, 4.9, X - 0.6, 4.9, HEAD)
ax.text(X, 9.0, f"flags {mac['csFlagNamedEthAm']}% of benign group mentions",
        fontsize=FSS, color=BENIGN, weight="bold", va="center")
ax.text(X, 6.6, f"({mac['csFlagNoneEthAm']}% if no group is named)", fontsize=FSS, color=BENIGN, va="center")
ax.text(X, 4.0, f"misses {100 - int(mac['imRecMean'])}% of implicit hate", fontsize=FSS, color=HOSTILE,
        weight="bold", va="center")
ax.text(X, 1.4, f"AUC  ICB {AUC['Icb'][1]:.2f}   CMCS {AUC['Cmcs'][1]:.2f}", fontsize=FSS, color="0.15",
        va="center")
# learned but unused, between the two outputs
ax.annotate("", xy=(X + 1.0, 10.6), xytext=(X + 1.0, 16.6),
            arrowprops=dict(arrowstyle="<->", lw=0.8, color="0.35", shrinkA=0, shrinkB=0))
ax.text(X + 2.6, 13.6, "learned but unused", fontsize=FS, weight="bold", va="center")

# ---- the fix ---------------------------------------------------------------------------------
box(80.6, 0.6, 19.1, 13.4, ec="0.3", ls="--", lw=0.8)
ax.text(90.15, 11.8, "Retrain only the head", fontsize=FS, weight="bold", ha="center", va="center")
ax.text(90.15, 9.0, f"public data, PoE, {mac['rtCalLabels']} labels", fontsize=FSS, ha="center",
        va="center", color="0.3")
ax.text(90.15, 4.0, f"flags {mac['rtMrCutMin']}–{mac['rtMrCutMax']}% fewer benign\ngroup mentions at equal\n"
                   f"recall ({mac['rtMrAllDown']} of {mac['rtBodies']} encoders)", fontsize=FSS, ha="center",
        va="center", linespacing=1.1)
# bracket around the head's outputs, then into the fix
ax.plot([78.4, 78.9, 78.9, 78.4], [10.2, 10.2, 0.4, 0.4], color="0.3", lw=0.8)
arrow(78.9, 5.3, 80.6, 5.3, "0.3")
ax.text(0.3, 1.0, f"flagged by {kh} of {nh} Afaan Oromoo classifiers", fontsize=FSS, color=HOSTILE,
        va="baseline")
save(fig, "fig_where_v4")
print("hateful", kh, nh, AUC)
