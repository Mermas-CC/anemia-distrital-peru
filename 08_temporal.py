"""Validación temporal: ajustar con ENDES 2017-2022 y predecir la prevalencia distrital de 2023-2024."""
import importlib
import numpy as np, pandas as pd
from comun import *
from espacial import ajustar_predecir
from fay_herriot import ajustar
from validacion import bootstrap_dif, nuevo_ml
prep, esp = importlib.import_module("02_preparar"), importlib.import_module("07_espacial")
X, _, conj, Cs = esp.preparar(); nn = pd.read_parquet(CKPT / "ninos_2017_2024.parquet"); pos = pd.Index(X.UBIGEO)
ent, pru = nn[nn.ANIO <= 2022], nn[nn.ANIO >= 2023]
d1, p1 = prep.directo(ent, ent.anemia); d2, p2 = prep.directo(pru, pru.anemia)
tr = d1.merge(X, on="UBIGEO"); te = d2[d2.UBIGEO.isin(X.UBIGEO)].reset_index(drop=True); te["dep"] = te.UBIGEO.str[:2]; tr["dep"] = tr.UBIGEO.str[:2]
s, t = pos.get_indexer(tr.UBIGEO), pos.get_indexer(te.UBIGEO); s2B = ajustar(tr, TRAD + PCS).s2
print(f"Entrenamiento: {len(tr)} distritos, anemia {p1:.3f} | prueba: {len(te)} distritos, anemia {p2:.3f} | sin muestra previa: {(~te.UBIGEO.isin(tr.UBIGEO)).sum()}")
P = {"0: media nacional": np.full(len(te), p1)}
g = ent[ent.UBIGEO.isin(X.UBIGEO)].assign(dep=ent.UBIGEO.str[:2]); g["wy"] = g.w * g.anemia; md = g.groupby("dep")[["wy", "w"]].sum(); md = md.wy / md.w
P["0: media del departamento"] = te.dep.map(md).values
P["Directa 2017-2022"] = te.UBIGEO.map(tr.set_index("UBIGEO").p_dir).values
for nm, c in conj.items():
    f = ajustar(tr, c); e, _ = f.sintetico(X); e[s] = f.eblup; P[f"FH-{nm}"] = e[t]
    P[f"SFH-{nm}"] = ajustar_predecir(tr, c, s, X, Cs)[0][t]
for nm in ("A2: geo+censo", "B2: geo+censo+AE", "A3: geo+censo+ubicación", "B3: geo+censo+ubicación+AE"):
    m = nuevo_ml("RF").set_params(n_jobs=6).fit(tr[conj[nm]], tr.p_dir, sample_weight=1 / (s2B + tr.var_dir)); P[f"RF-{nm}"] = m.predict(X[conj[nm]])[t]
P = pd.DataFrame(P); w = 1 / (s2B + te.var_dir).values; con = te.UBIGEO.isin(tr.UBIGEO).values
filas = []
for grupo, k in (("todos", np.ones(len(te), bool)), ("con muestra previa", con), ("sin muestra previa", ~con)):
    for m in P:
        if P[m][k].isna().any(): continue
        e = P[m].values[k] - te.p_dir.values[k]; sesgo = np.average(e, weights=w[k])
        filas.append({"grupo": grupo, "modelo": m, "n": int(k.sum()), "RMSE_ponderado": np.sqrt(np.average(e ** 2, weights=w[k])), "RMSE_sin_sesgo": np.sqrt(np.average((e - sesgo) ** 2, weights=w[k])),
                      "sesgo": sesgo, "corr": np.corrcoef(P[m].values[k], te.p_dir.values[k])[0, 1] if P[m][k].nunique() > 1 else np.nan})
r = pd.DataFrame(filas).sort_values(["grupo", "RMSE_ponderado"]); r.to_csv(OUT / "validacion_temporal.csv", index=False)
e2 = P.sub(te.p_dir, axis=0) ** 2; difs = []
pares = [(f"{m}-{a}", f"{m}-{b}") for m in ("FH", "SFH") for a, b in esp.PARES] + [("SFH-A2: geo+censo", "FH-A2: geo+censo"), ("SFH-B2: geo+censo+AE", "FH-B2: geo+censo+AE"), ("FH-B2: geo+censo+AE", "SFH-A2: geo+censo"), ("FH-B2: geo+censo+AE", "0: media del departamento"), ("FH-B2: geo+censo+AE", "Directa 2017-2022")]
for grupo, k in (("todos", np.ones(len(te), bool)), ("con muestra previa", con), ("sin muestra previa", ~con)):
    for a, b in pares:
        if e2.loc[k, b].isna().any(): continue
        difs.append({"grupo": grupo, "modelo": a, "menos": b, **bootstrap_dif(e2[k].reset_index(drop=True), te[k].reset_index(drop=True), s2B, a, b)})
difs = pd.DataFrame(difs); difs.to_csv(OUT / "diferencias_temporal.csv", index=False)
print(r.round(4).to_string(index=False), difs.round(4).to_string(index=False), sep="\n\n")
