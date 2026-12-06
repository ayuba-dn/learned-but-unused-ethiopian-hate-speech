"""Appendix figure: real Amharic EthioHate posts that are benign by the dataset's original label, name a
listed group, and are flagged by at least 9 of the 10 classifiers that cover the dataset (census thresholds:
10% false positives on the AfriHate dev half). Drawn as a figure because Ge'ez cannot be typeset by the
paper's pdflatex build.
Selection: among such posts, those the gpt-5.4-mini triage (encoder_pilot/all_triaged_full.csv) also
labelled not_hate, then read by us; personal names of private users avoided. None of the five is in the
150-post native-speaker check. Translations are ours. Every count is recomputed and asserted here."""
import os, re, sys, textwrap
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from style import plt, BENIGN, FULL_W, save

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from common import release  # noqa: E402
REL = release()["release"]
sys.path.remove(HERE); del sys.modules["common"]  # census.py imports a different module named common
os.environ["CENSUS_OUT"] = os.path.join(HERE, "results", REL, "census")
sys.path.insert(0, os.path.join(ROOT, "experiments", "studies", "census"))
import census as C  # noqa: E402

_F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "NotoSansEthiopic-Regular.ttf")
fm.fontManager.addfont(_F)
GEEZ = fm.FontProperties(family=[fm.FontProperties(fname=_F).get_name(), "DejaVu Sans"], size=7.5)
FS = 7.5
MIN_K = 9
# EthioHate row -> our English translation
POSTS = {
    45610: "No peoples have lived together in such love and respect, above all joined by marriage, as the "
           "Amhara and the Oromo. May [God] uproot only the devil that has come between you.",
    20838: "Jawar and OLF, stop. You did not decide that I would be born Oromo, and you will not decide "
           "my being Ethiopian either.",
    34181: "The Prime Minister said extremists, not Amhara. You are misleading the community by twisting his "
           "words. Did you expect him to say ‘well done’? Such blind hatred leads nowhere and "
           "is good for none of us.",
    49225: "The joint force of OPDO/ODP/OLF seems to be trying to run the Amhara region as its guardian.",
    45606: "To begin with, he is Abiy’s enemy; he can write and stage more drama than this. The effort "
           "to separate Abiy from the Oromo people will not succeed.",
}

# flags of every classifier on Amharic EthioHate, exactly as in census.py
t, S = C.load()
dv = C.dev_half(t)
c = t[(t.set == "ethiohate") & (t.lang == "amharic")].reset_index(drop=True)
dvl = dv[dv.lang == "amharic"]
F = {}
for k, sc in S.items():
    if not all(x in sc for x in dvl.text[:5]) or not all(x in sc for x in c.text[:5]):
        continue
    grp = next((v for pre, v in C.SEEN.items() if k.startswith(pre)), None)
    keep = np.array([x in sc and not (grp and isinstance(sb, str) and grp in sb) for x, sb in zip(c.text, c.seen_by)])
    if keep.mean() < 0.5:
        continue
    thr = float(np.quantile([sc[x] for x, g in zip(dvl.text, dvl.gold) if g == 0], 0.9))
    F[k] = np.array([(sc[x] > thr) if kp else np.nan for x, kp in zip(c.text, keep)], float)
F = pd.DataFrame(F)
c["k"], c["n"] = F.sum(axis=1).values, F.notna().sum(axis=1).values
tri = pd.read_csv(os.path.join(ROOT, "experiments", "studies", "encoder_pilot", "all_triaged_full.csv"))
tri = dict(zip(tri.text[(tri.lang == "amharic") & (tri.error == "FP")], tri.gpt[(tri.lang == "amharic") & (tri.error == "FP")]))
pool = c[(c.gold == 0) & c.named & (c.k >= MIN_K)]
print("benign, names a group, flagged by >=", MIN_K, ":", len(pool), "of", int(((c.gold == 0) & c.named).sum()))

rows = []
for r, gloss in POSTS.items():
    e = c[c.row == r].iloc[0]
    assert e.gold == 0 and e.named and e.k >= MIN_K and tri.get(e.text) == "not_hate", r
    shown = re.sub(r"\?{2,}", "", re.sub(r"@USER\s*", "", e.text)).strip()  # user mentions, lost emoji
    rows.append((shown, gloss, int(e.k), int(e.n), ", ".join(e.G)))

# ---- draw ------------------------------------------------------------------------------------
WRAP_G, WRAP_E = 52, 66
blocks = [(textwrap.wrap(g, WRAP_G), textwrap.wrap(e, WRAP_E), k, n, grp) for g, e, k, n, grp in rows]
LH = 0.135  # inches per line
H = sum(max(len(a), len(b) + 1) for a, b, *_ in blocks) * LH + 0.12 * len(blocks) + 0.1
fig = plt.figure(figsize=(FULL_W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FULL_W); ax.set_ylim(H, 0); ax.axis("off")
y = 0.05
for i, (ge, en, k, n, grp) in enumerate(blocks):
    for j, line in enumerate(ge):
        ax.text(0.02, y + (j + 0.75) * LH, line, fontproperties=GEEZ, va="baseline", color="0.1")
    for j, line in enumerate(en):
        ax.text(3.55, y + (j + 0.75) * LH, line, fontsize=FS, style="italic", va="baseline", color="0.25")
    ax.text(3.55, y + (len(en) + 0.75) * LH, f"names {grp}; flagged by {k} of {n} classifiers", fontsize=FS,
            color=BENIGN, va="baseline")
    y += max(len(ge), len(en) + 1) * LH + 0.12
    if i < len(blocks) - 1:
        ax.plot([0.02, FULL_W - 0.02], [y - 0.06, y - 0.06], color="0.85", lw=0.5)
save(fig, "fig_overflag_examples")
for g, e, k, n, grp in rows:
    print(k, n, grp)
