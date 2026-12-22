"""Datos por partición sin fuga: la GVF, la media nacional, la estandarización, la imputación y el PCA se estiman SOLO con los distritos de entrenamiento."""
import numpy as np, pandas as pd
from sklearn.decomposition import PCA
from comun import *
from fay_herriot import ajustar

SOCIO = ["pct_rural", "pct_lengua_indigena", "pct_analfabetismo", "pct_superior", "pct_sis", "pct_viv_sin_agua_red", "pct_viv_sin_desague_red",
         "pct_viv_sin_electricidad_red", "pct_hog_internet", "pobreza"]
UBIC = ["lat", "lon", "lat2", "lon2", "latlon", "alt2"]
CONJ = {"A: geo": TRAD, "B: geo+AE": TRAD + PCS, "A2: geo+censo": TRAD + SOCIO, "B2: geo+censo+AE": TRAD + SOCIO + PCS,
        "A3: geo+censo+ubicación": TRAD + SOCIO + UBIC, "B3: geo+censo+ubicación+AE": TRAD + SOCIO + UBIC + PCS}
EXTRA = {"C: solo AE": PCS, "S: solo pobreza+censo": SOCIO, "L0: ubicación+altitud": ["alt_m"] + UBIC, "L1: ubicación+altitud+AE": ["alt_m"] + UBIC + PCS}

def crudas(anios):
    """Covariables sin estandarizar para los distritos con geometría; embeddings = media de los años indicados."""
    r = pd.read_parquet(CKPT / "covariables_crudas.parquet").set_index("UBIGEO")
    e = sum(pd.read_parquet(CKPT / f"emb_distrito_{a}.parquet").set_index("UBIGEO")[BANDAS].loc[r.index] for a in anios) / len(anios)
    return r.join(e)

def estadisticas(n, y, marco):
    """Suma por distrito y varianza de linealización de Taylor con estratos (dominio: los conglomerados del estrato fuera del distrito aportan cero)."""
    g = n[["UBIGEO", "clus", "w", "ANIO"]].copy(); g["y"] = np.asarray(y); g["wy"] = g.w * g.y
    t = g.groupby("UBIGEO").agg(n=("y", "size"), W=("w", "sum"), wy=("wy", "sum"), n_anios=("ANIO", "nunique")); t["p_dir"] = t.wy / t.W
    g = g.join(t[["p_dir"]], on="UBIGEO"); g["z"] = g.w * (g.y - g.p_dir)
    zc = g.groupby(["UBIGEO", "clus"]).z.sum().reset_index(); t["m"] = zc.groupby("UBIGEO").size(); s2 = (zc.z ** 2).groupby(zc.UBIGEO).sum()
    t["v_sin_estratos"] = np.where(t.m > 1, t.m / (t.m - 1).clip(lower=1) * s2 / t.W ** 2, np.nan)
    zc = zc.merge(marco[["clus", "estrato", "n_h"]], on="clus", how="left", validate="m:1"); assert zc.n_h.notna().all() and (zc.n_h > 1).all()
    h = zc.assign(z2=zc.z ** 2).groupby(["UBIGEO", "estrato"]).agg(S=("z", "sum"), SS=("z2", "sum"), n_h=("n_h", "first"))
    t["v_obs"] = (h.n_h / (h.n_h - 1) * (h.SS - h.S ** 2 / h.n_h)).groupby("UBIGEO").sum() / t.W ** 2
    return t

def elegibles(t, R): return t.index[(t.n >= 5) & (t.m >= 2) & t.index.isin(R.index)]

def gvf(t, ent, v="v_obs"):
    """Función generalizada de varianza ajustada en `ent` y evaluada en todos los distritos de t."""
    e = t.loc[ent]; pn = e.wy.sum() / e.W.sum(); srs = lambda d: (lambda ps: ps * (1 - ps) / d.n)((d.n * d.p_dir + 2 * pn) / (d.n + 2))
    k = e[(e.m >= 5) & e.p_dir.between(.02, .98) & (e[v] > 0)]; x, l = np.log(srs(k)), np.log(k[v]); b, a = np.polyfit(x, l, 1); r = l - a - b * x
    return np.exp(a + b * np.log(srs(t))) * np.exp(r).mean(), {"a": a, "b": b, "r2": 1 - r.var() / l.var(), "deff_mediano": float((k[v] / srs(k)).median())}

def matriz(R, ent):
    """Covariables de todos los distritos con medianas, medias, desviaciones y PCA de los distritos `ent`."""
    c = R[TRAD + SOCIO + ["lat", "lon"]]; c = c.fillna(c.loc[ent].median()); c = (c - c.loc[ent].mean()) / c.loc[ent].std()
    c["lat2"], c["lon2"], c["latlon"], c["alt2"] = c.lat ** 2, c.lon ** 2, c.lat * c.lon, c.alt_m ** 2
    E = R[BANDAS]; E = (E - E.loc[ent].mean()) / E.loc[ent].std(); pca = PCA(10, svd_solver="full").fit(E.loc[ent])
    return c.join(pd.DataFrame(pca.transform(E), index=R.index, columns=PCS)), pca.explained_variance_ratio_.sum()

def particion(R, t, ent, v="v_obs"):
    """(datos de entrenamiento, matriz de todos los distritos, varianza de todos, σ²u de FH-B en entrenamiento, información)."""
    X, ve = matriz(R, ent); var, info = gvf(t, ent, v); tr = X.loc[ent].assign(p_dir=t.p_dir, var_dir=var).reset_index(names="UBIGEO")
    s2 = ajustar(tr, CONJ["B: geo+AE"]).s2; return tr, X, var, s2, {**info, "var_pca": ve, "s2B": s2}

def marco_ninos(): return pd.read_parquet(CKPT / "ninos_2017_2024.parquet"), pd.read_parquet(CKPT / "marco.parquet")
