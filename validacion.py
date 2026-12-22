"""Validación dejando fuera un departamento, con todo lo aprendido (PCA, GVF, pesos) reestimado en cada partición."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from fay_herriot import ajustar
from particiones import elegibles, particion

def nuevo_ml(tipo, **k):
    if tipo == "RF": return RandomForestRegressor(**{"n_estimators": 500, "min_samples_leaf": 10, "max_features": .5, "random_state": 0, "n_jobs": 1, **k})
    return HistGradientBoostingRegressor(**{"max_depth": 3, "learning_rate": .03, "max_iter": 300, "min_samples_leaf": 30, "l2_regularization": 1.0, "random_state": 0, **k})

def _pliegue(R, t, dep, fh, ml, v, sfh, Cs):
    el = elegibles(t, R); ent, te = el[el.str[:2] != dep], el[el.str[:2] == dep]
    tr, X, var, s2, info = particion(R, t, ent, v); Xt = X.loc[te].reset_index(names="UBIGEO"); out = []
    def agrega(nm, pred, vp=np.nan, rho=np.nan): out.append(pd.DataFrame({"modelo": nm, "UBIGEO": te, "dep": dep, "pred": pred, "var_pred": vp, "rho": rho, "p_dir": t.p_dir[te].values, "var_dir": var[te].values, "w": 1 / (s2 + var[te].values)}))
    for nm, c in fh.items(): agrega(f"FH-{nm}" if c else "Constante", *ajustar(tr, c).sintetico(Xt))
    for nm, (tipo, c, k) in ml.items(): agrega(nm, nuevo_ml(tipo, **k).fit(tr[c], tr.p_dir, sample_weight=1 / (s2 + tr.var_dir)).predict(Xt[c]))
    if sfh:
        from espacial import ajustar_predecir
        s, q = R.index.get_indexer(ent), R.index.get_indexer(te)
        for nm, c in sfh.items(): p, vp, i = ajustar_predecir(tr, c, s, X, Cs); agrega(f"SFH-{nm}", p[q], vp[q], i["rho"])
    return pd.concat(out), {"dep": dep, **info}

def lodo(R, t, fh={}, ml={}, v="v_obs", sfh={}, Cs=None, n_jobs=8):
    deps = sorted(elegibles(t, R).str[:2].unique()); r = Parallel(n_jobs=n_jobs)(delayed(_pliegue)(R, t, d, fh, ml, v, sfh, Cs) for d in deps)
    cv = pd.concat([x[0] for x in r], ignore_index=True); cv["err"] = cv.pred - cv.p_dir; return cv, pd.DataFrame([x[1] for x in r])

def metricas(cv):
    def f(g):
        con = g.var_pred.notna().all()
        return pd.Series({"RMSE_ponderado": np.sqrt(np.average(g.err ** 2, weights=g.w)), "RMSE": np.sqrt((g.err ** 2).mean()), "RMSE_sin_ruido": np.sqrt(max((g.err ** 2 - g.var_dir).mean(), 0)),
                          "sesgo": g.err.mean(), "corr": np.corrcoef(g.pred, g.p_dir)[0, 1], "cobertura95": (g.err.abs() <= 1.96 * np.sqrt(g.var_pred + g.var_dir)).mean() if con else np.nan,
                          "rho_medio": g.rho.mean(), "distritos": len(g)})
    return cv.groupby("modelo").apply(f, include_groups=False).sort_values("RMSE_ponderado")

def bootstrap_dif(cv, m1, m0, B=2000):
    """RMSE ponderado de m1 menos m0 (mismos distritos y pesos), IC 95 % remuestreando departamentos."""
    a, b = (cv[cv.modelo == m].set_index("UBIGEO").sort_index() for m in (m1, m0)); assert a.index.equals(b.index)
    w, dep = a.w.values, a.dep.values; ea, eb = a.err.values ** 2, b.err.values ** 2; deps = np.unique(dep); rng = np.random.default_rng(0)
    S = np.array([[(w * ea)[dep == d].sum(), (w * eb)[dep == d].sum(), w[dep == d].sum()] for d in deps])
    r = lambda s: np.sqrt(s[..., 0] / s[..., 2]) - np.sqrt(s[..., 1] / s[..., 2])
    reps = r(S[rng.integers(0, len(deps), (B, len(deps)))].sum(1)); g = pd.DataFrame({"d": dep, "a": ea, "b": eb}).groupby("d").mean()
    return {"modelo": m1, "menos": m0, "dif": float(r(S.sum(0))), "ic95_inf": np.quantile(reps, .025), "ic95_sup": np.quantile(reps, .975), "dep_mejora": int((g.a < g.b).sum()), "dep_total": len(deps)}
