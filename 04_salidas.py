"""Estimaciones distritales (CSV) y mapas (en inglés, PNG de 400 ppp y PDF vectorial)."""
import importlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from comun import *

dist = importlib.import_module("02_preparar").distritos()
pred, d = (pd.read_parquet(CKPT / f"{f}.parquet") for f in ("pred", "directo")); d = d[d.en_modelo]   # la estimación directa solo se publica con >= 5 niños y >= 2 conglomerados
final = dist.drop(columns="geometry").merge(d[["UBIGEO", "n", "m", "p_dir", "var_dir"]], on="UBIGEO", how="left").merge(pred, on="UBIGEO", how="left")
final["en_modelo"] = final.UBIGEO.isin(d.UBIGEO); final["se_directo"] = np.sqrt(final.pop("var_dir"))
for k in ("A", "B", "C", "A2", "B2", "A3", "B3", "S"): final[f"se_fh{k}"] = np.sqrt(final.pop(f"mse{k}"))
for k in ("B", "B2"):
    final[f"fh{k}_ic95_inf"] = (final[f"fh{k}"] - 1.96 * final[f"se_fh{k}"]).clip(0, 1)
    final[f"fh{k}_ic95_sup"] = (final[f"fh{k}"] + 1.96 * final[f"se_fh{k}"]).clip(0, 1)
    final[f"fh{k}_cv"] = final[f"se_fh{k}"] / final[f"fh{k}"]
final = final.rename(columns={"n": "ninos_muestra", "m": "conglomerados"})
final.to_csv(OUT / "estimaciones_anemia_distrital_2017_2024.csv", index=False, encoding="utf-8-sig")
fuera = ((final.fhB2 < 0) | (final.fhB2 > 1)).sum()
print(f"Distritos: {len(final)} | con estimación FH-B2: {final.fhB2.notna().sum()} | fuera de [0,1]: {fuera}")

mapa = dist.dropna(subset=["geometry"]).merge(final[["UBIGEO", "p_dir", "fhB2", "se_fhB2"]], on="UBIGEO", how="left")
fig, ejes = plt.subplots(1, 3, figsize=(11, 6))
for ax, (col, tit, cmap, vmax) in zip(ejes, [("p_dir", "A. Direct estimate (ENDES)", "OrRd", .8), ("fhB2", "B. Fay–Herriot estimate (FH-B2)", "OrRd", .8),
                                             ("se_fhB2", "C. Standard error of B", "Purples", None)]):
    mapa.plot(column=col, ax=ax, cmap=cmap, vmin=0, vmax=vmax, legend=True, linewidth=.1, edgecolor="#999999",
              legend_kwds={"orientation": "horizontal", "shrink": .7, "pad": .02, "label": "Standard error" if col == "se_fhB2" else "Anemia prevalence"}, missing_kwds={"color": "#e0e0e0"})
    ax.set_title(tit, fontsize=11); ax.axis("off")
fig.tight_layout(); [fig.savefig(OUT / f"fig_maps.{e}", dpi=400, bbox_inches="tight") for e in ("png", "pdf")]
