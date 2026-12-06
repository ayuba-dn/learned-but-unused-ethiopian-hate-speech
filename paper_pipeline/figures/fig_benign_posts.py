"""Figure (Section 5.1): three real Amharic EthioHate posts, benign by the original label, naming a group and
flagged by >= 9 of the 10 classifiers scored in Amharic (selection and counts asserted in
fig_overflag_examples.py). Formerly Figure 2(c) in fig1_teaser_v4.py; column width for legibility."""
import os, sys, textwrap
from matplotlib import font_manager as fm
from style import plt, COL_W, save
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "NotoSansEthiopic-Regular.ttf")
fm.fontManager.addfont(FONT)
FS_SMALL = 7.5
H = 2.15
fig = plt.figure(figsize=(COL_W, H))
axe = fig.add_axes([0, 0, 1, 1]); axe.axis("off")
# (c) three real benign posts that name a group; counts from fig_overflag_examples (asserted there)
import fig_overflag_examples as OE  # noqa: E402  (recomputes the census flags and asserts the selection)
# Ge'ez excerpts must be substrings of the post; [...] marks a cut; translations match the excerpt only
SHOW = [(45610, "inter-group solidarity",
         ["እንደ አማራና ኦሮሞኮ ተዋዶ ተከባብሮ እና በተለይ በጋብቻ ተጣምሮ የኖረ ህዝብ የለም"],
         "No peoples have lived together in such love and respect, above all joined by marriage, as the Amhara and the Oromo."),
        (20838, "self-identification",
         ["ኦሮሞ ሆኘ እንዲወለድ አልወሰናችሁልኝምም ኢትዮጵያዊነተንም አትወስኑልኝም"],
         "[…] You did not decide that I would be born Oromo, and you will not decide my being Ethiopian either."),
        (34181, "counter-speech",
         ["ጠሚሩ ፅንፈኛ እንጅ አማራ አላሉም", "እንዲህ አይነት ጭፍን ጥላቻ የትም አያደርስም"],
         "The Prime Minister said extremists, not Amhara. […] Such blind hatred leads nowhere.")]
axe.set_xlim(0, 1); axe.set_ylim(1, 0)
GZ = fm.FontProperties(family=[fm.FontProperties(fname=FONT).get_name(), "DejaVu Sans"], size=FS_SMALL)
fm.fontManager.addfont(FONT)
import textwrap  # noqa: E402
LH = 0.122 / H
yy = 0.005
cell = OE.c.set_index("row")
for r, tag, parts, gloss in SHOW:
    post = " ".join(cell.loc[r, "text"].split())
    assert all(p in post for p in parts), r
    k, n = int(cell.loc[r, "k"]), int(cell.loc[r, "n"])
    assert k >= OE.MIN_K
    axe.text(0.02, yy + 0.033, tag, fontsize=FS_SMALL, weight="bold", color="0.15", va="baseline")
    cw, x0 = 0.024, 0.985 - n * 0.027
    for j in range(n):
        axe.add_patch(plt.Rectangle((x0 + j * 0.027, yy - 0.009), cw, 0.042, fc="#6F8FAF" if j < k else "white",
                                    ec="#6F8FAF", lw=0.5, transform=axe.transData))
    axe.text(x0 - 0.02, yy + 0.033, f"{k}/{n}", fontsize=FS_SMALL, ha="right", va="baseline",
             color="0.25")
    ge = " […] ".join(parts) + ("" if gloss.endswith("either.") or r != 45610 else "")
    ge = ("[…] " + ge) if gloss.startswith("[…]") else ge
    glines = textwrap.wrap(ge, 60)
    for j, line in enumerate(glines):
        axe.text(0.02, yy + 0.088 + j * LH, line, fontproperties=GZ, va="baseline", color="0.1")
    elines = textwrap.wrap(f"‘{gloss}’", 78)
    for j, line in enumerate(elines):
        axe.text(0.02, yy + 0.088 + (len(glines) + j) * LH, line, fontsize=FS_SMALL, style="italic",
                 va="baseline", color="0.3")
    yy += 0.088 + (len(glines) + len(elines)) * LH + 0.012
    print(r, k, n, len(glines), len(elines))
print("yy", yy)
fig.set_size_inches(COL_W, H * yy + 0.02); axe.set_ylim(yy + 0.01, 0)
save(fig, "fig_benign_posts")
