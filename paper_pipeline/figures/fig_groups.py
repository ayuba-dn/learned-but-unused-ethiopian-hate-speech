"""Figure (Section 5.1): standardised flag ratio by named group and language on the benign public posts
(census_groups.json, 'all' posts; same numbers as the csSfr* macros). Dot = ratio, line = 95% bootstrap
interval, n = benign posts naming the group. Dashed line at 1 = same false positive rate as posts naming
no group. Groups with fewer posts than the census minimum are not in the file."""
import json, os, sys
import numpy as np
from style import plt, BENIGN, HOSTILE, COL_W, save
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import release  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = json.load(open(os.path.join(HERE, "results", release()["release"], "census", "census_groups.json")))
LANG = {"amharic": "Amharic", "oromo": "Afaan Oromoo", "tigrinya": "Tigrinya"}
BIG = {"Amhara", "Oromo", "Tigray"}
rows, ylab, yy, y = [], [], [], 0.0
for lang in ("amharic", "oromo", "tigrinya"):
    items = sorted(G[lang].items(), key=lambda kv: kv[1]["all"]["sfr"])
    for g, v in items:
        a = v["all"]
        rows.append((y, a["sfr"], a["ci"][0], a["ci"][1], g in BIG))
        ylab.append(f"{g} (n={a['n']})"); yy.append(y); y += 1
    rows.append(("lang", LANG[lang], y - len(items) / 2 - 0.5)); y += 0.9

fig, ax = plt.subplots(figsize=(COL_W, 3.0))
for r in rows:
    if r[0] == "lang":
        continue
    yv, s, lo, hi, big = r
    col = "0.1" if big else "0.6"
    ax.plot([lo, hi], [yv, yv], color=col, lw=1.0)
    ax.plot([s], [yv], "o", color=col, ms=3.5)
ax.axvline(1, color="0.5", lw=0.6, ls="--")
ax.set_yticks(yy, ylab, fontsize=6.3)
ax.set_xlim(0, 8)
ax.set_xlabel("Standardised flag ratio on benign posts")
for r in rows:
    if r[0] == "lang":
        ax.text(7.9, r[2], r[1], fontsize=6.5, ha="right", va="center", color="0.3", style="italic")
for r in rows[1:]:
    pass
seps = [r[2] + 0 for r in rows if r[0] == "lang"]
ys = [yv for yv in yy]
# light separators between languages
bounds = []
cur = 0
for lang in ("amharic", "oromo"):
    cur += len(G[lang]); bounds.append(yy[cur - 1] + 0.95)
for b in bounds:
    ax.axhline(b, color="0.85", lw=0.5)
ax.invert_yaxis()
save(fig, "fig_groups")
