"""Celdas 3.2, 5.1, 6.1 y 6.5: armoniza ENDES, PCA de AlphaEarth, estimación directa y covariables."""
import geopandas as gpd, numpy as np, pandas as pd, pyreadstat
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from comun import *

def leer_sav(path, cols=None):
    _, meta = pyreadstat.read_sav(path, metadataonly=True)
    usar = [c for c in meta.column_names if cols is None or c.upper() in cols]
    df, _ = pyreadstat.read_sav(path, usecols=usar); df.columns = [c.upper() for c in df.columns]; return df
def ubigeo(s):
    return s.apply(lambda v: None if pd.isna(v) else (str(int(v)).zfill(6) if isinstance(v, (int, float, np.integer, np.floating)) else str(v).strip().zfill(6)))

def distritos():
    d = gpd.read_file(RAW / "peru_distrital_simple.geojson").to_crs(4326).rename(columns={"IDDIST": "UBIGEO"})
    d = d[["UBIGEO", "NOMBDIST", "NOMBPROV", "NOMBDEP", "geometry"]]; d["UBIGEO"] = d.UBIGEO.astype(str).str.zfill(6); return d

def ninos_endes(dist):
    dist_geo = dist.dropna(subset=["geometry"])[["UBIGEO", "geometry"]]
    COLS_H = ["HHID", "UBIGEO", "HV001", "HV005", "HV021", "HV022", "HV023", "HV024", "HV025", "HV040", "LATITUDY", "LONGITUDX", "LAT_CCPP", "LONG_CCPP"]
    nin = []
    for a in ANIOS:
        h = leer_sav(buscar_sav(RAW / f"{a}_hogar", "RECH0")[0], COLS_H); h["ANIO"] = a
        k = leer_sav(buscar_sav(RAW / f"{a}_antropometria", "RECH6")[0], ["HHID", "HC1", "HC53", "HC56", "HC57"])
        if "UBIGEO" not in h.columns:   # 2017 no trae UBIGEO: se asigna por la coordenada del conglomerado
            pts = h.groupby("HV001", as_index=False).agg(lat=("LAT_CCPP", "first"), lon=("LONG_CCPP", "first")).dropna()
            g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs=4326)
            g = gpd.sjoin(g, dist_geo, how="left", predicate="within").drop_duplicates("HV001")
            h["UBIGEO"] = h.HV001.map(g.set_index("HV001")["UBIGEO"])
        h["altitud"] = h.groupby("HV001").HV040.transform("median")
        nin.append(k.merge(h.drop(columns=["LAT_CCPP", "LONG_CCPP", "HV040"], errors="ignore"), on="HHID", how="left"))
    n = pd.concat(nin, ignore_index=True); n["UBIGEO"] = ubigeo(n["UBIGEO"])
    n = n[n.HC1.between(6, 35) & n.HC57.notna() & n.UBIGEO.notna()].copy()
    n["anemia"] = n.HC57.isin([1, 2, 3]).astype(int)       # 1 severa, 2 moderada, 3 leve; 4 = no anémico
    n["w"] = n.HV005 / 1e6; n["w"] = n["w"] / n.groupby("ANIO")["w"].transform("mean")
    n["clus"] = n.ANIO.astype(str) + "_" + n.HV001.astype(int).astype(str)
    return n

def directo(n, y):
    """Estimación directa por distrito, varianza de diseño por conglomerados y suavizado GVF."""
    g = n[["UBIGEO", "clus", "w", "ANIO"]].copy(); g["y"] = np.asarray(y); g["wy"] = g.w * g.y
    t = g.groupby("UBIGEO").agg(n=("y", "size"), W=("w", "sum"), wy=("wy", "sum"), n_anios=("ANIO", "nunique")); t["p_dir"] = t.wy / t.W
    g = g.join(t[["p_dir"]], on="UBIGEO"); g["z"] = g.w * (g.y - g.p_dir)
    zc = g.groupby(["UBIGEO", "clus"]).z.sum(); t["m"] = zc.groupby("UBIGEO").size(); s2 = (zc ** 2).groupby("UBIGEO").sum()
    t["v_obs"] = np.where(t.m > 1, t.m / (t.m - 1).clip(lower=1) * s2 / t.W ** 2, np.nan)
    pn = g.wy.sum() / g.w.sum(); ps = (t.n * t.p_dir + 2 * pn) / (t.n + 2); srs = ps * (1 - ps) / t.n
    ok = (t.m >= 5) & t.p_dir.between(0.02, 0.98) & (t.v_obs > 0)
    b, a = np.polyfit(np.log(srs[ok]), np.log(t.v_obs[ok]), 1); res = np.log(t.v_obs[ok]) - (a + b * np.log(srs[ok]))
    t["var_dir"] = np.exp(a + b * np.log(srs)) * np.exp(res).mean()
    return t[(t.n >= 5) & (t.m >= 2)].reset_index()[["UBIGEO", "n", "m", "n_anios", "p_dir", "v_obs", "var_dir"]], float(pn)

def z(df): return (df - df.mean()) / df.std()

def covariables(dist):
    emb = pd.concat([pd.read_parquet(CKPT / f"emb_distrito_media_{d}.parquet") for d in sorted(dist.NOMBDEP.dropna().unique())], ignore_index=True)
    E = StandardScaler().fit_transform(emb[BANDAS]); pca = PCA(n_components=20, random_state=0).fit(E)
    print("Varianza acumulada con 10 PCs:", round(float(pca.explained_variance_ratio_[:10].sum()), 3))
    X = pd.DataFrame(pca.transform(E)[:, :10], columns=PCS); X.insert(0, "UBIGEO", emb.UBIGEO.values)
    c = dist[["UBIGEO"]].copy()
    for v in TRAD: c = c.merge(pd.read_parquet(CKPT / f"cov_{v}.parquet"), on="UBIGEO", how="left")
    for v in ("dens_pob", "luces", "acceso_min"): c[v] = np.log1p(c[v].clip(lower=0))
    c[TRAD] = z(c[TRAD].fillna(c[TRAD].median()))
    s = pd.read_parquet(CKPT / "cov_socio.parquet"); SOCIO = [k for k in s if k != "UBIGEO"]
    X = X.merge(c, on="UBIGEO"); s = X[["UBIGEO"]].merge(s, on="UBIGEO", how="left"); s[SOCIO] = z(s[SOCIO].fillna(s[SOCIO].median()))
    return X.merge(s, on="UBIGEO"), SOCIO

if __name__ == "__main__":
    dist = distritos(); n = ninos_endes(dist); X, SOCIO = covariables(dist); d, pn = directo(n, n.anemia)
    base = d.merge(X, on="UBIGEO"); base["dep"] = base.UBIGEO.str[:2]
    n.to_parquet(CKPT / "ninos_2017_2024.parquet"); X.to_parquet(CKPT / "covariables.parquet"); base.to_parquet(CKPT / "base.parquet"); d.to_parquet(CKPT / "directo.parquet")
    print(f"Niños: {len(n)} | anemia nacional ponderada: {pn:.4f} | distritos con covariables: {len(X)} | en el modelo: {len(base)}")
