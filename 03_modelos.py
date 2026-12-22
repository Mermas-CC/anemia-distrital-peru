"""Celdas 6.2, 6.3 y 6.6: Fay-Herriot, RF y GBM con validación por departamento."""
import numpy as np, pandas as pd
from comun import *
from fay_herriot import ajustar
from validacion import bootstrap_dif, lodo_fh, lodo_ml

base = pd.read_parquet(CKPT / "base.parquet"); X = pd.read_parquet(CKPT / "covariables.parquet")
SOCIO = [c for c in X if c not in ["UBIGEO"] + PCS + TRAD]
FHS = {"0: constante": [], "FH-A: tradicionales": TRAD, "FH-B: trad + PCs": TRAD + PCS, "FH-C: solo PCs": PCS,
       "FH-A2: geo + pobreza + censo": TRAD + SOCIO, "FH-B2: geo + pobreza + censo + PCs": TRAD + SOCIO + PCS, "FH-S: solo pobreza + censo": SOCIO}
MLS = {"tradicionales": TRAD, "trad + PCs": TRAD + PCS, "geo + pobreza + censo": TRAD + SOCIO, "geo + pobreza + censo + PCs": TRAD + SOCIO + PCS}

pred, res, coefs = X[["UBIGEO"]].copy(), [], []
pos = pd.Index(X.UBIGEO).get_indexer(base.UBIGEO)
for nm, cols in FHS.items():
    if not cols: continue
    f = ajustar(base, cols); key = nm.split(":")[0].removeprefix("FH-"); assert f.converge, nm
    est, mse = f.sintetico(X); est[pos] = f.eblup; mse[pos] = f.mse      # EBLUP con muestra, sintético sin muestra
    pred[f"fh{key}"], pred[f"mse{key}"] = est, mse
    res.append({"modelo": nm, "sigma2_u": f.s2, "loglik": f.loglik, "AIC": f.AIC, "BIC": f.BIC, "cv_medio": (np.sqrt(f.mse) / f.eblup).mean()})
    coefs.append(f.coeficientes().assign(modelo=nm))
res = pd.DataFrame(res); s2B = float(res.loc[res.modelo == "FH-B: trad + PCs", "sigma2_u"].iloc[0])
res.to_csv(OUT / "comparacion_modelos.csv", index=False); pd.concat(coefs).to_csv(OUT / "coeficientes_fh.csv", index=False)
pred.to_parquet(CKPT / "pred.parquet")

cv = pd.concat([lodo_fh(base, nm, c) for nm, c in FHS.items()] + [lodo_ml(base, [(f"{t}: {nm}", c, t) for t in ("RF", "GBM") for nm, c in MLS.items()], s2B)], ignore_index=True)
cv = cv.merge(base[["UBIGEO", "dep", "n", "p_dir", "var_dir"]], on="UBIGEO"); cv["err"] = cv.pred - cv.p_dir
def met(d):
    w = 1 / (s2B + d.var_dir)
    return pd.Series({"RMSE": np.sqrt((d.err ** 2).mean()), "RMSE_ponderado": np.sqrt(np.average(d.err ** 2, weights=w)),
                      "RMSE_sin_ruido": np.sqrt(max((d.err ** 2 - d.var_dir).mean(), 0)), "sesgo": d.err.mean(), "corr": np.corrcoef(d.pred, d.p_dir)[0, 1]})
tabla = cv.groupby("modelo")[["err", "var_dir", "pred", "p_dir"]].apply(met).sort_values("RMSE_ponderado")
tabla.to_csv(OUT / "validacion.csv"); cv.to_parquet(CKPT / "cv_lodo.parquet")

e2 = cv.assign(e2=cv.err ** 2).pivot(index="UBIGEO", columns="modelo", values="e2"); info = base.set_index("UBIGEO").loc[e2.index]
pares = [("FH-B2: geo + pobreza + censo + PCs", "FH-A2: geo + pobreza + censo"), ("FH-B: trad + PCs", "FH-A: tradicionales"), ("FH-B: trad + PCs", "FH-A2: geo + pobreza + censo")]
difs = pd.DataFrame([{"modelo": a, "menos": b, **bootstrap_dif(e2, info, s2B, a, b)} for a, b in pares]); difs.to_csv(OUT / "diferencias_rmse_bootstrap.csv", index=False)
print(tabla.round(4).to_string(), res.round(4).to_string(index=False), difs.round(4).to_string(index=False), sep="\n\n")
