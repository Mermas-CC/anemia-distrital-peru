"""Embeddings AlphaEarth medios por distrito y AÑO desde la copia pública (Source Cooperative, CC-BY 4.0). No pide cuenta de Earth Engine.

Usa la pirámide de 640 m de cada COG (media de los píxeles de 10 m) y pondera cada píxel por la fracción cubierta por el distrito.
Uso: python 00_embeddings.py AÑO [AÑO...]
"""
import importlib, sys, time
from concurrent.futures import ThreadPoolExecutor
import geopandas as gpd, numpy as np, pandas as pd, rasterio, requests
from rasterio.features import rasterize
from rasterio.transform import Affine
from comun import *
URL = "https://data.source.coop/tge-labs/aef/v1/annual/"; F, S = 64, 8     # factor de la pirámide y submuestreo para la cobertura
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=1, GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tiff", GDAL_HTTP_TIMEOUT=60)

def indice():
    f = RAW / "aef_indice.parquet"
    if not f.exists(): f.write_bytes(requests.get(URL + "aef_index_stac_geoparquet.parquet", timeout=120).content)
    g = gpd.read_parquet(f).cx[-81.4:-68.6, -18.4:0.1]
    return g.assign(anio=g.datetime.dt.year, url=[a["data"]["href"].split("/annual/")[1] for a in g.assets])[["anio", "url", "geometry"]]

def tesela(url, dist):
    with rasterio.Env(**ENV), rasterio.open("/vsicurl/" + URL + url) as s:
        n = s.width // F; a = s.read(out_shape=(64, n, n)); T, crs = s.transform, s.crs
    a = a[:, ::-1] if T.e > 0 else a                                           # los COG van de abajo arriba
    arriba = T.f + T.e * s.height if T.e > 0 else T.f; p = 10 * F / S
    d = dist.to_crs(crs); d = d.cx[T.c:T.c + 10 * s.width, arriba - 10 * s.height:arriba]
    if d.empty or (a == -128).all(): return None
    z = rasterize(zip(d.geometry, range(1, len(d) + 1)), out_shape=(n * S, n * S), transform=Affine(p, 0, T.c, 0, -p, arriba), dtype="int32")
    pix = np.arange(n * n).reshape(n, n).repeat(S, 0).repeat(S, 1); k = z > 0
    w = pd.DataFrame({"i": z[k] - 1, "p": pix[k]}).value_counts().reset_index(name="w")
    v = a.reshape(64, -1).T; w = w[(v[w.p] != -128).all(1)]
    v = v[w.p].astype(float); v = (v / 127.5) ** 2 * np.sign(v) * w.w.values[:, None]
    r = pd.DataFrame(v, columns=BANDAS).assign(UBIGEO=d.UBIGEO.values[w.i], peso=w.w.values)
    return r.groupby("UBIGEO").sum()

def anual(anio, idx, dist):
    f = CKPT / f"emb_distrito_{anio}.parquet"
    if f.exists(): return
    t = time.time(); g = idx[(idx.anio == anio)]; g = g[g.intersects(dist.union_all().envelope)]
    g = gpd.sjoin(g, dist[["geometry"]], predicate="intersects")[["url"]].drop_duplicates()
    with ThreadPoolExecutor(16) as ex: r = [x for x in ex.map(lambda u: tesela(u, dist), g.url) if x is not None]
    r = pd.concat(r).groupby("UBIGEO").sum(); r[BANDAS] = r[BANDAS].div(r.peso, axis=0)
    r.reset_index().drop(columns="peso").to_parquet(f); print(anio, len(g), "teselas", len(r), "distritos", f"{time.time()-t:.0f} s", flush=True)

if __name__ == "__main__":
    dist = importlib.import_module("02_preparar").distritos().dropna(subset=["geometry"]); dist["geometry"] = dist.geometry.make_valid(); idx = indice()
    for a in map(int, sys.argv[1:] or ANIOS): anual(a, idx, dist)
