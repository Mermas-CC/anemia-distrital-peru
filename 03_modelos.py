"""Ajuste con todos los distritos muestreados y validación por departamento (FH, RF, GBM), sin fuga entre particiones."""
import numpy as np, pandas as pd
from comun import *
from fay_herriot import ajustar
from particiones import CONJ, EXTRA, crudas, elegibles, estadisticas, marco_ninos, particion
from validacion import bootstrap_dif, lodo, metricas

if __name__ == "__main__":
    n, marco = marco_ninos(); R = crudas(ANIOS); t = estadisticas(n, n.anemia, marco); el = elegibles(t, R); tr, X, var, s2, info = particion(R, t, el)
    print("Distritos en el modelo:", len(el), {k: round(float(v), 4) for k, v in info.items()})
    fh = {**CONJ, "C: solo AE": EXTRA["C: solo AE"], "S: solo pobreza+censo": EXTRA["S: solo pobreza+censo"]}
    pred, res, coefs = pd.DataFrame(index=X.index), [], []
    for nm, cols in fh.items():
        f = ajustar(tr, cols); assert f.converge, nm; k = nm.split(":")[0]; e, m = f.sintetico(X); q = X.index.get_indexer(el); e[q], m[q] = f.eblup, f.mse
        pred[f"fh{k}"], pred[f"mse{k}"] = e, m; coefs.append(f.coeficientes().assign(modelo=nm))
        res.append({"modelo": nm, "sigma2_u": f.s2, "loglik": f.loglik, "AIC": f.AIC, "BIC": f.BIC, "cv_medio": (np.sqrt(f.mse) / f.eblup).mean()})
    pd.DataFrame(res).to_csv(OUT / "comparacion_modelos.csv", index=False); pd.concat(coefs).to_csv(OUT / "coeficientes_fh.csv", index=False)
    pred.reset_index().to_parquet(CKPT / "pred.parquet"); pd.Series(info).to_csv(OUT / "ajuste_info.csv")
    t.assign(var_dir=var, en_modelo=t.index.isin(el)).reset_index().to_parquet(CKPT / "directo.parquet")
    ml = {f"{a}-{nm}": (a, CONJ[nm], {}) for a in ("RF", "GBM") for nm in ("A: geo", "B: geo+AE", "A2: geo+censo", "B2: geo+censo+AE", "A3: geo+censo+ubicación", "B3: geo+censo+ubicación+AE")}
    B2 = CONJ["B2: geo+censo+AE"]      # sensibilidad a hiperparámetros: no se elige ninguno, solo se informa el rango
    ml |= {f"hip-RF-hoja{h}-var{v}": ("RF", B2, {"min_samples_leaf": h, "max_features": v}) for h in (5, 10, 20) for v in (.33, .5)}
    ml |= {f"hip-GBM-prof{p}-hoja{h}": ("GBM", B2, {"max_depth": p, "min_samples_leaf": h}) for p in (2, 3, 4) for h in (15, 30)}
    cv, inf = lodo(R, t, fh={"0": [], **fh}, ml=ml); m = metricas(cv); m.to_csv(OUT / "validacion.csv"); inf.to_csv(OUT / "particiones_info.csv", index=False)
    b2 = "FH-B2: geo+censo+AE"; pares = [(b2, "FH-A2: geo+censo"), ("FH-B: geo+AE", "FH-A: geo"), ("FH-B: geo+AE", "FH-A2: geo+censo"), ("FH-B3: geo+censo+ubicación+AE", "FH-A3: geo+censo+ubicación"), (b2, "FH-A3: geo+censo+ubicación")]
    pares += [(b2, f"{a}-B2: geo+censo+AE") for a in ("RF", "GBM")] + [(f"{a}-{y}", f"{a}-{x}") for a in ("RF", "GBM") for x, y in (("A2: geo+censo", "B2: geo+censo+AE"), ("A3: geo+censo+ubicación", "B3: geo+censo+ubicación+AE"))]
    d = pd.DataFrame([bootstrap_dif(cv, a, b) for a, b in pares]); d.to_csv(OUT / "diferencias_rmse_bootstrap.csv", index=False)
    print(m.round(4).to_string(), pd.DataFrame(res).round(4).to_string(index=False), d.round(4).to_string(index=False), inf.describe().round(3).to_string(), sep="\n\n")
