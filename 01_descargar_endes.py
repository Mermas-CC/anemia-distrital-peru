"""Descarga los límites distritales y, del INEI, los módulos ENDES 2017-2024 (hogar y antropometría). Salta lo ya descargado."""
import io, time, zipfile
from concurrent.futures import ThreadPoolExecutor
import requests
from comun import ANIOS, COD_ENCUESTA, RAW, buscar_sav, modulo

BASE = "https://proyectos.inei.gob.pe/iinei/srienaho/descarga/SPSS/"

def bajar(tarea):
    anio, clave = tarea
    carpeta = RAW / f"{anio}_{clave}"
    if buscar_sav(carpeta):
        return f"ya   {anio} {clave}"
    carpeta.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}{COD_ENCUESTA[anio]}-Modulo{modulo(anio, clave)}.zip"
    for intento in range(3):
        try:
            r = requests.get(url, timeout=300, headers={"User-Agent": "Mozilla/5.0"}); r.raise_for_status()
            zipfile.ZipFile(io.BytesIO(r.content)).extractall(carpeta)
            return f"OK   {anio} {clave} {len(r.content)/1e6:.1f} MB"
        except Exception as e:
            err = e; time.sleep(5)
    raise RuntimeError(f"FALLÓ {url}: {err}")

LIMITES = "https://raw.githubusercontent.com/juaneladio/peru-geojson/master/peru_distrital_simple.geojson"

if __name__ == "__main__":
    f = RAW / "peru_distrital_simple.geojson"
    if not f.exists():
        r = requests.get(LIMITES, timeout=120); r.raise_for_status(); f.write_bytes(r.content)
    with ThreadPoolExecutor(4) as ex:   # 4 a la vez, para no cargar el servidor del INEI
        for m in ex.map(bajar, [(a, c) for a in ANIOS for c in ("hogar", "antropometria")]):
            print(m, flush=True)
