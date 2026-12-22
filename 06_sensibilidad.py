"""Celda 8.1: controles de ubicación/altitud y sensibilidad al criterio de anemia (OMS 2024)."""
import importlib
import numpy as np, pandas as pd
from comun import *
from fay_herriot import ajustar
from validacion import bootstrap_dif, lodo_fh, lodo_ml
prep = importlib.import_module("02_preparar")
nn = pd.read_parquet(CKPT / "ninos_2017_2024.parquet"); X = pd.read_parquet(CKPT / "covariables.parquet"); base = pd.read_parquet(CKPT / "base.parquet")
SOCIO = [c for c in X if c not in ["UBIGEO"] + PCS + TRAD]
s2B = ajustar(base, TRAD + PCS).s2
assert nn.altitud.between(0, 6000).all()

aj24 = np.where(nn.altitud >= 500, 0.0056384 * nn.altitud + 0.0000003 * nn.altitud ** 2, 0.0)   # OMS 2024 / NTS 213-MINSA, g/L
ESC = {"actual (ENDES HC57)": nn.anemia.values, "OMS 2024": ((nn.HC53 - aj24) < np.where(nn.HC1 <= 23, 105, 110)).astype(int).values,
       "sin ajuste por altitud": (nn.HC53 < 110).astype(int).values}

pt = prep.distritos().dropna(subset=["geometry"]); rp = pt.geometry.make_valid().representative_point()
loc = pd.DataFrame({"UBIGEO": pt.UBIGEO.values, "lat": rp.y.values, "lon": rp.x.values}).merge(pd.read_parquet(CKPT / "cov_alt_m.parquet").rename(columns={"alt_m": "alt_loc"}), on="UBIGEO")
v = ["lat", "lon", "alt_loc"]; loc[v] = prep.z(loc[v].fillna(loc[v].median()))
loc["lat2"], loc["lon2"], loc["latlon"], loc["alt2"] = loc.lat ** 2, loc.lon ** 2, loc.lat * loc.lon, loc.alt_loc ** 2
LOC = ["lat", "lon", "lat2", "lon2", "latlon", "alt_loc", "alt2"]; LOC3 = [c for c in LOC if c != "alt_loc"]   # en A3/B3 la altitud ya está en TRAD
XT = X.merge(loc, on="UBIGEO"); assert len(XT) == len(X)
CONJ = {"L0: ubicación+altitud": LOC, "L1: ubicación+altitud+PCs": LOC + PCS, "A: geo": TRAD, "B: geo+PCs": TRAD + PCS, "A2: geo+censo": TRAD + SOCIO,
        "B2: geo+censo+PCs": TRAD + SOCIO + PCS, "A3: geo+censo+ubicación": TRAD + SOCIO + LOC3, "B3: geo+censo+ubicación+PCs": TRAD + SOCIO + LOC3 + PCS}
PARES = [("FH-L1: ubicación+altitud+PCs", "FH-L0: ubicación+altitud"), ("FH-B: geo+PCs", "FH-A: geo"), ("FH-B2: geo+censo+PCs", "FH-A2: geo+censo"),
         ("FH-B3: geo+censo+ubicación+PCs", "FH-A3: geo+censo+ubicación"), ("RF-L1: ubicación+altitud+PCs", "RF-L0: ubicación+altitud")]
filas, difs = [], []
for esc, y in ESC.items():
    d, pn = prep.directo(nn, y); d = d.merge(XT, on="UBIGEO"); d["dep"] = d.UBIGEO.str[:2]
    full = {f"FH-{k}": ajustar(d, c) for k, c in CONJ.items()}
    c = pd.concat([lodo_fh(d, f"FH-{k}", c) for k, c in CONJ.items()] + [lodo_ml(d, [(f"RF-{k}", CONJ[k], "RF") for k in CONJ if k[:2] in ("L0", "L1", "B2", "B3")], s2B)], ignore_index=True)
    c = c.merge(d[["UBIGEO", "dep", "p_dir", "var_dir"]], on="UBIGEO"); c["err"] = c.pred - c.p_dir; c["w"] = 1 / (s2B + c.var_dir)
    c["dentro"] = np.where(c.var_pred.notna(), (c.err.abs() <= 1.96 * np.sqrt(c.var_pred + c.var_dir)).astype(float), np.nan)
    for mod, g in c.groupby("modelo", sort=False):
        f = full.get(mod)
        filas.append({"escenario": esc, "modelo": mod, "RMSE_pond": np.sqrt(np.average(g.err ** 2, weights=g.w)), "RMSE": np.sqrt((g.err ** 2).mean()), "corr": np.corrcoef(g.pred, g.p_dir)[0, 1],
                      "cobertura95": g.dentro.mean(), "cv_eblup": (np.sqrt(f.mse) / f.eblup).mean() if f else np.nan, "distritos": len(g), "anemia_nacional": pn})
    e2 = c.assign(e2=c.err ** 2).pivot(index="UBIGEO", columns="modelo", values="e2"); info = d.set_index("UBIGEO").loc[e2.index]
    difs += [{"escenario": esc, "con_PCs": a, "sin_PCs": b, **bootstrap_dif(e2, info, s2B, a, b)} for a, b in PARES]
filas, difs = pd.DataFrame(filas), pd.DataFrame(difs)
filas.to_csv(OUT / "metricas_por_escenario.csv", index=False); difs.to_csv(OUT / "diferencias_por_escenario.csv", index=False)
print(filas.round(4).to_string(index=False), difs.round(4).to_string(index=False), sep="\n\n")
