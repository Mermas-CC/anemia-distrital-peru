"""Armoniza la ENDES, arma el marco de conglomerados con estratos y reúne las covariables sin transformar."""
import geopandas as gpd, numpy as np, pandas as pd, pyreadstat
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
    nin, marco = [], []
    for a in ANIOS:
        h = leer_sav(buscar_sav(RAW / f"{a}_hogar", "RECH0")[0], COLS_H); h["ANIO"] = a
        k = leer_sav(buscar_sav(RAW / f"{a}_antropometria", "RECH6")[0], ["HHID", "HC1", "HC53", "HC56", "HC57"])
        if "UBIGEO" not in h.columns:   # 2017 no trae UBIGEO: se asigna por la coordenada del conglomerado
            pts = h.groupby("HV001", as_index=False).agg(lat=("LAT_CCPP", "first"), lon=("LONG_CCPP", "first")).dropna()
            g = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.lon, pts.lat), crs=4326)
            g = gpd.sjoin(g, dist_geo, how="left", predicate="within").drop_duplicates("HV001")
            h["UBIGEO"] = h.HV001.map(g.set_index("HV001")["UBIGEO"])
        marco.append(h[["ANIO", "HV001", "HV022", "HV023", "HV025"]].drop_duplicates(["ANIO", "HV001"]))
        h["altitud"] = h.groupby("HV001").HV040.transform("median")
        nin.append(k.merge(h.drop(columns=["LAT_CCPP", "LONG_CCPP", "HV040"], errors="ignore"), on="HHID", how="left"))
    n = pd.concat(nin, ignore_index=True); n["UBIGEO"] = ubigeo(n["UBIGEO"])
    n = n[n.HC1.between(6, 35) & n.HC57.notna() & n.UBIGEO.notna()].copy()
    n["anemia"] = n.HC57.isin([1, 2, 3]).astype(int)       # 1 severa, 2 moderada, 3 leve; 4 = no anémico
    n["w"] = n.HV005 / 1e6; n["w"] = n["w"] / n.groupby("ANIO")["w"].transform("mean")
    n["clus"] = n.ANIO.astype(str) + "_" + n.HV001.astype(int).astype(str)
    return n, estratos(pd.concat(marco, ignore_index=True))

def estratos(k):
    """Estrato de muestreo por año (región x HV022). Los de un solo conglomerado se unen al estrato región x área del mismo año."""
    k["clus"] = k.ANIO.astype(str) + "_" + k.HV001.astype(int).astype(str); g = k.ANIO.astype(str) + "_" + k.HV023.astype(int).astype(str)
    k["estrato"] = g + "_" + k.HV022.astype(int).astype(str); solo = k.groupby("estrato").clus.transform("size") == 1; print("Estratos:", k.estrato.nunique(), "| con un solo conglomerado:", int(solo.sum()))
    # se une todo el estrato pequeño con otro de la misma región, área y año
    for i in k.index[solo]:
        o = k[(k.ANIO == k.ANIO[i]) & (k.HV023 == k.HV023[i]) & (k.index != i)]; m = o[o.HV025 == k.HV025[i]]; k.loc[i, "estrato"] = (m if len(m) else o).estrato.mode()[0]
    k["n_h"] = k.groupby("estrato").clus.transform("size"); return k

def covariables_crudas(dist):
    d = dist.dropna(subset=["geometry"]); rp = d.geometry.make_valid().representative_point(); c = pd.DataFrame({"UBIGEO": d.UBIGEO.values, "lat": rp.y.values, "lon": rp.x.values})
    for v in TRAD: c = c.merge(pd.read_parquet(CKPT / f"cov_{v}.parquet"), on="UBIGEO", how="left", validate="1:1")
    for v in ("dens_pob", "luces", "acceso_min"): c[v] = np.log1p(c[v].clip(lower=0))
    return c.merge(pd.read_parquet(CKPT / "cov_inei.parquet"), on="UBIGEO", how="left", validate="1:1").sort_values("UBIGEO")

if __name__ == "__main__":
    dist = distritos(); n, marco = ninos_endes(dist); c = covariables_crudas(dist)
    n.to_parquet(CKPT / "ninos_2017_2024.parquet"); marco.to_parquet(CKPT / "marco.parquet"); c.to_parquet(CKPT / "covariables_crudas.parquet")
    print(f"Niños: {len(n)} | anemia nacional ponderada: {np.average(n.anemia, weights=n.w):.4f} | distritos con covariables: {len(c)} | sin dato: {c.isna().sum()[lambda x: x > 0].to_dict()}")
