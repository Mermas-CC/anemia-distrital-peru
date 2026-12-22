"""Celdas 7.1 y 7.2: estimaciones distritales (CSV) y mapas. Añade FH-B2 (con pobreza y censo), que el notebook no exportaba."""
import importlib
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from comun import *

dist = importlib.import_module("02_preparar").distritos()
pred, d, base = (pd.read_parquet(CKPT / f"{f}.parquet") for f in ("pred", "directo", "base"))
final = dist.drop(columns="geometry").merge(d[["UBIGEO", "n", "m", "p_dir", "var_dir"]], on="UBIGEO", how="left").merge(pred, on="UBIGEO", how="left")
final["en_modelo"] = final.UBIGEO.isin(base.UBIGEO); final["se_directo"] = np.sqrt(final.pop("var_dir"))
for k in ("A", "B", "C", "A2", "B2", "S"): final[f"se_fh{k}"] = np.sqrt(final.pop(f"mse{k}"))
for k in ("B", "B2"):
    final[f"fh{k}_ic95_inf"] = (final[f"fh{k}"] - 1.96 * final[f"se_fh{k}"]).clip(0, 1)
    final[f"fh{k}_ic95_sup"] = (final[f"fh{k}"] + 1.96 * final[f"se_fh{k}"]).clip(0, 1)
    final[f"fh{k}_cv"] = final[f"se_fh{k}"] / final[f"fh{k}"]
final = final.rename(columns={"n": "ninos_muestra", "m": "conglomerados"})
final.to_csv(OUT / "estimaciones_anemia_distrital_2017_2024.csv", index=False, encoding="utf-8-sig")
fuera = ((final.fhB2 < 0) | (final.fhB2 > 1)).sum()
print(f"Distritos: {len(final)} | con estimación FH-B2: {final.fhB2.notna().sum()} | fuera de [0,1]: {fuera}")

mapa = dist.dropna(subset=["geometry"]).merge(final[["UBIGEO", "p_dir", "fhB2", "se_fhB2"]], on="UBIGEO", how="left")
fig, ejes = plt.subplots(1, 3, figsize=(19, 9))
for ax, (col, tit, cmap, vmax) in zip(ejes, [("p_dir", "A. Estimación directa (ENDES)", "OrRd", .8), ("fhB2", "B. Fay-Herriot + AlphaEarth, pobreza y censo", "OrRd", .8),
                                             ("se_fhB2", "C. Error estándar del modelo B", "Purples", None)]):
    mapa.plot(column=col, ax=ax, cmap=cmap, vmin=0, vmax=vmax, legend=True, linewidth=.1, edgecolor="#999999",
              legend_kwds={"orientation": "horizontal", "shrink": .7, "pad": .02}, missing_kwds={"color": "#e0e0e0"})
    ax.set_title(tit, fontsize=12); ax.axis("off")
fig.suptitle("Anemia en niños de 6 a 35 meses por distrito, 2017–2024 (gris: sin dato)", fontsize=15)
fig.savefig(OUT / "mapas_anemia_distrital.png", dpi=200, bbox_inches="tight")
