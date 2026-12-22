"""Fay-Herriot espacial (SAR) frente al básico, validación por departamento, con y sin AlphaEarth."""
import importlib
import pandas as pd
from joblib import Parallel, delayed, dump, load
from comun import *
from espacial import ajustar_predecir, covarianzas, pesos
from particiones import CONJ, crudas, elegibles, estadisticas, marco_ninos, particion
from validacion import bootstrap_dif, lodo, metricas
PARES = [("B: geo+AE", "A: geo"), ("B2: geo+censo+AE", "A2: geo+censo"), ("B3: geo+censo+ubicación+AE", "A3: geo+censo+ubicación")]

def cov_sar(R):
    f = CKPT / "sar_covarianzas.joblib"
    if not f.exists():
        W, n = pesos(importlib.import_module("02_preparar").distritos().dropna(subset=["geometry"]), R.index); print("Distritos aislados unidos al vecino más cercano:", n, "| vecinos medios:", round((W > 0).sum(1).mean(), 1)); dump(covarianzas(W), f)
    return load(f, mmap_mode="r")

if __name__ == "__main__":
    n, marco = marco_ninos(); R = crudas(ANIOS); t = estadisticas(n, n.anemia, marco); Cs = cov_sar(R); el = elegibles(t, R); tr, X, *_ = particion(R, t, el)
    r = Parallel(n_jobs=6)(delayed(ajustar_predecir)(tr, c, R.index.get_indexer(el), X, Cs) for c in CONJ.values())
    pd.DataFrame([{"modelo": k, **i} for k, (_, _, i) in zip(CONJ, r)]).to_csv(OUT / "parametros_espacial.csv", index=False)
    cv, _ = lodo(R, t, fh=CONJ, sfh=CONJ, Cs=Cs); m = metricas(cv)
    pares = [(f"{k}-{a}", f"{k}-{b}") for k in ("FH", "SFH") for a, b in PARES] + [(f"SFH-{a}", f"FH-{a}") for a in CONJ] + [("FH-B2: geo+censo+AE", "SFH-A2: geo+censo"), ("FH-B2: geo+censo+AE", "FH-A3: geo+censo+ubicación")]
    d = pd.DataFrame([bootstrap_dif(cv, a, b) for a, b in pares]); m.to_csv(OUT / "validacion_espacial.csv"); d.to_csv(OUT / "diferencias_espacial.csv", index=False)
    print(pd.read_csv(OUT / "parametros_espacial.csv").round(4).to_string(index=False), m.round(4).to_string(), d.round(4).to_string(index=False), sep="\n\n")
