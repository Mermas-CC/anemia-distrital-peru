"""Validación temporal prospectiva: todo (encuesta, GVF, PCA y embeddings) usa solo 2017-2022; se predice la prevalencia distrital de 2023-2024."""
import importlib
import numpy as np, pandas as pd
from comun import *
from espacial import ajustar_predecir
from fay_herriot import ajustar
from particiones import CONJ, crudas, elegibles, estadisticas, gvf, marco_ninos, particion
from validacion import bootstrap_dif, metricas, nuevo_ml
esp = importlib.import_module("07_espacial")

def experimento(anios_emb):
    nn, marco = marco_ninos(); R = crudas(anios_emb); a, b = nn[nn.ANIO <= 2022], nn[nn.ANIO >= 2023]
    t1, t2 = estadisticas(a, a.anemia, marco), estadisticas(b, b.anemia, marco); e1, e2 = elegibles(t1, R), elegibles(t2, R); tr, X, v1, s2, info = particion(R, t1, e1)
    v2 = gvf(t2, e2)[0]; p1 = np.average(a.anemia, weights=a.w); s, q = R.index.get_indexer(e1), R.index.get_indexer(e2)     # la GVF de 2023-2024 solo entra en los pesos de la métrica
    P = {"0: media nacional": np.full(len(e2), p1)}; g = t1[t1.index.isin(R.index)]; md = g.groupby(g.index.str[:2])[["wy", "W"]].sum(); P["0: media del departamento"] = pd.Series(e2.str[:2]).map(md.wy / md.W).values
    P["Directa 2017-2022"] = tr.set_index("UBIGEO").p_dir.reindex(e2).values
    for nm, c in CONJ.items():
        f = ajustar(tr, c); e, _ = f.sintetico(X); e[s] = f.eblup; P[f"FH-{nm}"] = e[q]; P[f"SFH-{nm}"] = ajustar_predecir(tr, c, s, X, esp.cov_sar(R))[0][q]
    for nm in ("A2: geo+censo", "B2: geo+censo+AE", "A3: geo+censo+ubicación", "B3: geo+censo+ubicación+AE"): P[f"RF-{nm}"] = nuevo_ml("RF", n_jobs=4).fit(tr[CONJ[nm]], tr.p_dir, sample_weight=1 / (s2 + tr.var_dir)).predict(X[CONJ[nm]])[q]
    cv = pd.concat([pd.DataFrame({"modelo": m, "UBIGEO": e2, "dep": e2.str[:2], "pred": p, "p_dir": t2.p_dir[e2].values, "var_dir": v2[e2].values, "w": 1 / (s2 + v2[e2].values), "var_pred": np.nan, "rho": np.nan}) for m, p in P.items()], ignore_index=True)
    cv["err"] = cv.pred - cv.p_dir; print(f"Embeddings {anios_emb[0]}-{anios_emb[-1]} | ajuste: {len(e1)} distritos ({p1:.3f}) | prueba: {len(e2)} ({np.average(b.anemia, weights=b.w):.3f}) | sin muestra previa: {(~e2.isin(e1)).sum()}"); return cv, set(e1)

if __name__ == "__main__":
    M, D = [], []; pares = [(f"{m}-{a}", f"{m}-{b}") for m in ("FH", "SFH") for a, b in esp.PARES] + [("RF-B2: geo+censo+AE", "RF-A2: geo+censo"), ("SFH-B2: geo+censo+AE", "FH-B2: geo+censo+AE"), ("FH-B2: geo+censo+AE", "SFH-A2: geo+censo"), ("FH-B2: geo+censo+AE", "FH-A3: geo+censo+ubicación"), ("FH-B2: geo+censo+AE", "0: media del departamento"), ("FH-B2: geo+censo+AE", "Directa 2017-2022"), ("FH-A2: geo+censo", "Directa 2017-2022"), ("FH-A3: geo+censo+ubicación", "Directa 2017-2022")]
    for emb in (list(range(2017, 2023)), ANIOS):          # el segundo reproduce la versión con fuga, solo para comparar
        cv, prev = experimento(emb); et = f"{emb[0]}-{emb[-1]}"; con = cv.UBIGEO.isin(prev)
        for grupo, k in (("todos", con | True), ("con muestra previa", con), ("sin muestra previa", ~con)):
            c = cv[k]; c = c[~c.modelo.isin(c.modelo[c.pred.isna()].unique())]; M.append(metricas(c).drop(columns=["cobertura95", "rho_medio"]).reset_index().assign(grupo=grupo, embeddings=et))
            c_ = c.assign(p=c.err * c.w).groupby("modelo")[["p", "w"]].sum(); M[-1]["sesgo_pond"] = M[-1].modelo.map(c_.p / c_.w)
            D += [{"grupo": grupo, "embeddings": et, **bootstrap_dif(c, a, b)} for a, b in pares if {a, b} <= set(c.modelo)]
    M, D = pd.concat(M), pd.DataFrame(D); M.to_csv(OUT / "validacion_temporal.csv", index=False); D.to_csv(OUT / "diferencias_temporal.csv", index=False)
    print(M[M.embeddings == "2017-2022"].round(4).to_string(index=False), D.round(4).to_string(index=False), sep="\n\n")
