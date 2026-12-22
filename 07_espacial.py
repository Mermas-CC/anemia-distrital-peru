"""Fay-Herriot espacial frente al básico, validación por departamento, con y sin AlphaEarth."""
import importlib, time
import numpy as np, pandas as pd
from joblib import Parallel, delayed, dump, load
from comun import *
from espacial import ajustar_predecir, covarianzas, pesos
from fay_herriot import ajustar
from validacion import bootstrap_dif, lodo_fh
prep = importlib.import_module("02_preparar")

def preparar():
    X = pd.read_parquet(CKPT / "covariables.parquet"); base = pd.read_parquet(CKPT / "base.parquet"); dist = prep.distritos()
    SOCIO = [c for c in X if c not in ["UBIGEO"] + PCS + TRAD]
    pt = dist.dropna(subset=["geometry"]); rp = pt.geometry.make_valid().representative_point()
    loc = pd.DataFrame({"UBIGEO": pt.UBIGEO.values, "lat": rp.y.values, "lon": rp.x.values})
    loc[["lat", "lon"]] = prep.z(loc[["lat", "lon"]]); X = X.merge(loc, on="UBIGEO")
    X["lat2"], X["lon2"], X["latlon"], X["alt2"] = X.lat ** 2, X.lon ** 2, X.lat * X.lon, X.alt_m ** 2
    U = ["lat", "lon", "lat2", "lon2", "latlon", "alt2"]
    base = base.merge(X[["UBIGEO"] + U], on="UBIGEO")
    conj = {"A: geo": TRAD, "B: geo+AE": TRAD + PCS, "A2: geo+censo": TRAD + SOCIO, "B2: geo+censo+AE": TRAD + SOCIO + PCS,
            "A3: geo+censo+ubicación": TRAD + SOCIO + U, "B3: geo+censo+ubicación+AE": TRAD + SOCIO + U + PCS}
    f = CKPT / "sar_cov.joblib"
    if not f.exists():
        W, n = pesos(dist, X.UBIGEO); print("Distritos aislados unidos al vecino más cercano:", n, "| vecinos medios:", round((W > 0).sum(1).mean(), 1)); dump(covarianzas(W), f)
    return X, base, conj, load(f, mmap_mode="r")

def pliegue(base, X, Cs, dep, nm, cols):
    pos = pd.Index(X.UBIGEO); tr, te = base[base.dep != dep], base[base.dep == dep]
    p, v, i = ajustar_predecir(tr, cols, pos.get_indexer(tr.UBIGEO), X, Cs); t = pos.get_indexer(te.UBIGEO)
    return pd.DataFrame({"modelo": f"SFH-{nm}", "UBIGEO": te.UBIGEO.values, "pred": p[t], "var_pred": v[t], "rho": i["rho"]})

PARES = [("B: geo+AE", "A: geo"), ("B2: geo+censo+AE", "A2: geo+censo"), ("B3: geo+censo+ubicación+AE", "A3: geo+censo+ubicación")]
if __name__ == "__main__":
    t0 = time.time(); X, base, conj, Cs = preparar(); s2B = ajustar(base, TRAD + PCS).s2; pos = pd.Index(X.UBIGEO)
    s = pos.get_indexer(base.UBIGEO)
    for nm, c in conj.items():
        p, v, i = ajustar_predecir(base, c, s, X, Cs); print(nm, {k: round(float(x), 4) for k, x in i.items()}, f"{time.time()-t0:.0f} s", flush=True)
    r = Parallel(n_jobs=8)(delayed(pliegue)(base, X, Cs, d, nm, c) for nm, c in conj.items() for d in base.dep.unique())
    cv = pd.concat(r + [lodo_fh(base, f"FH-{nm}", c) for nm, c in conj.items()], ignore_index=True).merge(base[["UBIGEO", "dep", "p_dir", "var_dir"]], on="UBIGEO")
    cv["err"] = cv.pred - cv.p_dir; cv.to_parquet(CKPT / "cv_espacial.parquet")
    t = cv.groupby("modelo").apply(lambda g: pd.Series({"RMSE_ponderado": np.sqrt(np.average(g.err ** 2, weights=1 / (s2B + g.var_dir))), "RMSE": np.sqrt((g.err ** 2).mean()),
        "corr": np.corrcoef(g.pred, g.p_dir)[0, 1], "cobertura95": (g.err.abs() <= 1.96 * np.sqrt(g.var_pred + g.var_dir)).mean(), "rho_medio": g.rho.mean()}), include_groups=False).sort_values("RMSE_ponderado")
    e2 = cv.assign(e2=cv.err ** 2).pivot(index="UBIGEO", columns="modelo", values="e2"); info = base.set_index("UBIGEO").loc[e2.index]
    pares = [(f"{m}-{a}", f"{m}-{b}") for m in ("FH", "SFH") for a, b in PARES] + [(f"SFH-{a}", f"FH-{a}") for a in conj] + [("FH-B2: geo+censo+AE", "SFH-A2: geo+censo"), ("FH-B2: geo+censo+AE", "FH-A3: geo+censo+ubicación")]
    d = pd.DataFrame([{"modelo": a, "menos": b, **bootstrap_dif(e2, info, s2B, a, b)} for a, b in pares])
    t.to_csv(OUT / "validacion_espacial.csv"); d.to_csv(OUT / "diferencias_espacial.csv", index=False)
    print(t.round(4).to_string(), d.round(4).to_string(index=False), f"{time.time()-t0:.0f} s", sep="\n\n")
