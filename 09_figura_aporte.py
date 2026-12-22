"""Figura del aporte de AlphaEarth: diferencia de RMSE ponderado con y sin embeddings, en departamentos no vistos."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
from comun import *

G = [("geo", "geo+AE", "Geography"), ("geo+censo", "geo+censo+AE", "Geography + census"), ("geo+censo+ubicación", "geo+censo+ubicación+AE", "Geography + census + location")]
M = [("FH", "Fay–Herriot"), ("SFH", "Spatial Fay–Herriot"), ("RF", "Random forest"), ("GBM", "Gradient boosting")]
D = pd.concat([pd.read_csv(OUT / f"diferencias_{f}.csv") for f in ("rmse_bootstrap", "espacial")]).drop_duplicates(["modelo", "menos"])
D["k"] = D.modelo.str.replace(r"-\w+: ", "|", regex=True); D["k0"] = D.menos.str.replace(r"-\w+: ", "|", regex=True); D = D.set_index(["k", "k0"])

plt.rcParams.update({"font.size": 9, "font.family": "sans-serif", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.3, 3.7)); y, ticks = 0, []
for a, b, l in G:
    ax.text(-.0182, y, l, fontweight="bold", va="center"); y += 1
    for m, n in M:
        if (f"{m}|{b}", f"{m}|{a}") not in D.index: continue
        r = D.loc[(f"{m}|{b}", f"{m}|{a}")]; ok = r.ic95_sup < 0
        ax.plot([r.ic95_inf, r.ic95_sup], [y, y], color="#1f4e8c", lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(r.dif, y, "o", ms=6.5, mec="#1f4e8c", mfc="#1f4e8c" if ok else "white", mew=1.5, zorder=3); ticks.append((y, n)); y += 1
    y += .4
ax.axvline(0, color="#555", lw=.9, zorder=1); ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks]); ax.set_ylim(y - .6, -.7); ax.set_xlim(-.0185, .0075)
ax.set_xlabel("Change in weighted RMSE from adding AlphaEarth (negative = better)"); ax.tick_params(left=False)
ax.grid(axis="x", color="#e6e6e6", lw=.7); ax.set_axisbelow(True)
for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
fig.tight_layout()
for e in ("pdf", "png"): fig.savefig(OUT / f"fig_gain.{e}", dpi=600)
