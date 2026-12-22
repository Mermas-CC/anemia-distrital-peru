"""Piezas comunes de la validación dejando fuera un departamento a la vez (LODO)."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from fay_herriot import ajustar

def nuevo_ml(tipo):
    if tipo == "RF": return RandomForestRegressor(n_estimators=500, min_samples_leaf=10, max_features=0.5, random_state=0, n_jobs=1)
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.03, max_iter=300, min_samples_leaf=30, l2_regularization=1.0, random_state=0)

def lodo_fh(d, nombre, cols):
    partes = []
    for dep in d.dep.unique():
        te = d[d.dep == dep]; pred, var = ajustar(d[d.dep != dep], cols).sintetico(te)
        partes.append(pd.DataFrame({"modelo": nombre, "UBIGEO": te.UBIGEO.values, "pred": pred, "var_pred": var}))
    return pd.concat(partes, ignore_index=True)

def _pliegue(d, dep, nombre, cols, tipo, s2B):
    tr, te = d[d.dep != dep], d[d.dep == dep]
    m = nuevo_ml(tipo).fit(tr[cols], tr.p_dir, sample_weight=1 / (s2B + tr.var_dir))
    return pd.DataFrame({"modelo": nombre, "UBIGEO": te.UBIGEO.values, "pred": m.predict(te[cols])})

def lodo_ml(d, modelos, s2B, n_jobs=8):
    """modelos = [(nombre, columnas, "RF"|"GBM")]. Un proceso de un hilo por departamento: con ~1200 filas es más rápido que muchos hilos."""
    return pd.concat(Parallel(n_jobs=n_jobs)(delayed(_pliegue)(d, dep, nm, c, t, s2B) for nm, c, t in modelos for dep in d.dep.unique()), ignore_index=True)

def bootstrap_dif(e2, info, s2B, m1, m0, B=2000):
    """RMSE ponderado de m1 menos m0, IC 95 % remuestreando departamentos."""
    w = (1 / (s2B + info.var_dir)).values; deps = info.dep.unique()
    idx = {d: np.where(info.dep.values == d)[0] for d in deps}
    rng = np.random.default_rng(0); a, b = e2[m1].values, e2[m0].values
    r = lambda i: np.sqrt(np.average(a[i], weights=w[i])) - np.sqrt(np.average(b[i], weights=w[i]))
    reps = [r(np.concatenate([idx[d] for d in rng.choice(deps, len(deps))])) for _ in range(B)]
    pdp = e2.assign(dep=info.dep.values).groupby("dep")[[m1, m0]].mean()
    return {"dif": r(np.arange(len(e2))), "ic95_inf": np.quantile(reps, .025), "ic95_sup": np.quantile(reps, .975),
            "dep_mejora": int((pdp[m1] < pdp[m0]).sum()), "dep_total": len(deps)}
