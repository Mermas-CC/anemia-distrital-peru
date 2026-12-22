"""Sensibilidad: criterio de anemia (OMS 2024, sin ajuste por altitud) y varianza de diseño sin estratos."""
import numpy as np, pandas as pd
from comun import *
from particiones import CONJ, EXTRA, crudas, estadisticas, marco_ninos
from validacion import bootstrap_dif, lodo, metricas

if __name__ == "__main__":
    nn, marco = marco_ninos(); R = crudas(ANIOS); assert nn.altitud.between(0, 6000).all()
    aj24 = np.where(nn.altitud >= 500, 0.0056384 * nn.altitud + 0.0000003 * nn.altitud ** 2, 0.0)   # OMS 2024 / NTS 213-MINSA, g/L
    ESC = {"principal": (nn.anemia.values, "v_obs"), "varianza sin estratos": (nn.anemia.values, "v_sin_estratos"),
           "OMS 2024": (((nn.HC53 - aj24) < np.where(nn.HC1 <= 23, 105, 110)).astype(int).values, "v_obs"), "sin ajuste por altitud": ((nn.HC53 < 110).astype(int).values, "v_obs")}
    fh = {**CONJ, "L0: ubicación+altitud": EXTRA["L0: ubicación+altitud"], "L1: ubicación+altitud+AE": EXTRA["L1: ubicación+altitud+AE"]}
    ml = {f"RF-{k}": ("RF", fh[k], {}) for k in ("L0: ubicación+altitud", "L1: ubicación+altitud+AE", "A2: geo+censo", "B2: geo+censo+AE", "A3: geo+censo+ubicación", "B3: geo+censo+ubicación+AE")}
    PARES = [("L1: ubicación+altitud+AE", "L0: ubicación+altitud"), ("B: geo+AE", "A: geo"), ("B2: geo+censo+AE", "A2: geo+censo"), ("B3: geo+censo+ubicación+AE", "A3: geo+censo+ubicación")]
    M, D = [], []
    for esc, (y, v) in ESC.items():
        t = estadisticas(nn, y, marco); cv, _ = lodo(R, t, fh, ml, v); M.append(metricas(cv).reset_index().assign(escenario=esc, anemia_nacional=np.average(y, weights=nn.w)))
        D += [{"escenario": esc, **bootstrap_dif(cv, f"{m}-{a}", f"{m}-{b}")} for m in ("FH", "RF") for a, b in PARES if f"{m}-{a}" in set(cv.modelo)]
    M, D = pd.concat(M), pd.DataFrame(D); M.to_csv(OUT / "metricas_por_escenario.csv", index=False); D.to_csv(OUT / "diferencias_por_escenario.csv", index=False)
    print(M[["escenario", "modelo", "RMSE_ponderado", "corr", "cobertura95", "anemia_nacional"]].round(4).to_string(index=False), D.round(4).to_string(index=False), sep="\n\n")
