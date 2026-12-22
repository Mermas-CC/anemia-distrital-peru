"""Celda 6.4: ¿los embeddings del entorno del conglomerado predicen la anemia fuera del departamento?"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from comun import *
if not all((CKPT / f"emb_cong_{a}.parquet").exists() for a in ANIOS):
    print("Sin embeddings por conglomerado (emb_cong_*): se omite este paso."); raise SystemExit
n = pd.read_parquet(CKPT / "ninos_2017_2024.parquet", columns=["clus", "w", "anemia"])
emb = pd.concat([pd.read_parquet(CKPT / f"emb_cong_{a}.parquet") for a in ANIOS], ignore_index=True)
k = n.assign(wy=n.w * n.anemia).groupby("clus").agg(wy=("wy", "sum"), W=("w", "sum"), n=("anemia", "size")); k["p"] = k.wy / k.W
k = k.join(emb.set_index("clus"), how="inner").dropna(subset=BANDAS); k = k[k.UBIGEO.notna()]
grupos = k.UBIGEO.astype(str).str[:2]; yhat = np.zeros(len(k)); y0 = np.zeros(len(k))
for tr, te in GroupKFold(n_splits=10).split(k, groups=grupos):
    m = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.03, max_iter=400, min_samples_leaf=50, random_state=0)
    yhat[te] = m.fit(k[BANDAS].iloc[tr], k.p.iloc[tr], sample_weight=k.n.iloc[tr]).predict(k[BANDAS].iloc[te])
    y0[te] = np.average(k.p.iloc[tr], weights=k.n.iloc[tr])
r2 = 1 - np.average((k.p - yhat) ** 2, weights=k.n) / np.average((k.p - y0) ** 2, weights=k.n)
print(f"Conglomerados: {len(k)} | R² fuera de departamento: {r2:.3f} | correlación: {np.corrcoef(k.p, yhat)[0,1]:.3f}")
