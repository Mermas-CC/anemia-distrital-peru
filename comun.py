"""Rutas y parámetros compartidos (celda 0.3 del notebook de Colab)."""
from pathlib import Path
RAIZ = Path(__file__).resolve().parent
RAW, CKPT, OUT = RAIZ / "datos/raw", RAIZ / "datos/ckpt", RAIZ / "salidas"
for p in (RAW, CKPT, OUT): p.mkdir(parents=True, exist_ok=True)

ANIOS = list(range(2017, 2025))
COD_ENCUESTA = {2017: 605, 2018: 638, 2019: 691, 2020: 739, 2021: 760, 2022: 786, 2023: 910, 2024: 968}
def modulo(anio, clave):   # el INEI renumeró los módulos en 2020
    antiguo, nuevo = {"hogar": 64, "antropometria": 74}, {"hogar": 1629, "antropometria": 1638}
    return (nuevo if anio >= 2020 else antiguo)[clave]
BANDAS = [f"A{i:02d}" for i in range(64)]
PCS = [f"PC{i+1}" for i in range(10)]
TRAD = ["alt_m", "pendiente", "dens_pob", "luces", "acceso_min"]

def buscar_sav(carpeta, prefijo=""):
    return sorted(f for f in Path(carpeta).rglob("*") if f.suffix.lower() == ".sav" and f.name.upper().startswith(prefijo.upper()))
