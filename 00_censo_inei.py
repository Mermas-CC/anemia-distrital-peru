"""Pobreza 2018 y Censo 2017 por distrito tomados directamente del INEI.

Pobreza: punto medio del intervalo de confianza del Anexo 2 del Mapa de Pobreza 2018 (el INEI no publica el punto central).
Censo: tablas por distrito del sistema de consulta REDATAM del INEI (censos2017.inei.gob.pe/redatam).
"""
import re, sys, time
import pandas as pd, requests
from comun import *
BASE = "https://censos2017.inei.gob.pe/bininei/RpWebStats.exe/"
DIR = RAW / "inei"; DIR.mkdir(exist_ok=True)

def consulta(nombre, tipo, **campos):
    f = DIR / f"{nombre}.html"
    if not f.exists():
        datos = {"MAIN": "WebServerMain.inl", "BASE": "CPV2017DI", "LANG": "esp", "CODIGO": "XXUSUARIOXX", "MODE": "RUN", "SELECTION": "ALL", "INLINESELECTION": "",
                 "FORMAT": "HTML", "UNIVERSE": "", "WEIGHT": "", "Submit": "Ejecutar", **campos}
        r = requests.post(BASE + tipo, data=datos, timeout=300); r.raise_for_status()
        u = re.search(r'https?://[^"]*TYPE=TMP', r.text).group(0).replace("&amp;", "&")
        t = requests.get(u, timeout=300); t.raise_for_status(); f.write_bytes(t.content); time.sleep(1)
    return f

def tabla(k):
    """Tabla de lista de áreas: un distrito por fila y una columna por categoría (conteos)."""
    t = pd.read_html(DIR / f"{k}.html", encoding="utf-8")[0].fillna("").astype(str)
    h = t.index[(t == "Código").any(axis=1)][0]; c = [j for j in t if t.at[h, j] == "Código"][0]; f = t[t[c].str.fullmatch(r"\d{6}")]
    r = pd.DataFrame({t.at[h, j]: pd.to_numeric(f[j].str.replace(r"[^\d]", "", regex=True).replace("", "0")) for j in t if j > c + 1 and t.at[h, j]})
    r.index = pd.Index(f[c], name="UBIGEO"); return r

def pct(t, cols): return 100 * t[list(cols)].sum(axis=1) / t.sum(axis=1)

def cruce(k, desde, categorias):
    """Porcentaje de personas de `desde` años o más en las categorías dadas, desde un cruce edad quinquenal x categoría por distrito."""
    t = pd.read_html(DIR / f"{k}.html", encoding="utf-8")[0].fillna("").astype(str); fil = t.values.tolist(); out, ub, cab = {}, None, None
    num = lambda x: int(re.sub(r"[^\d]", "", x) or 0)
    for r in fil:
        m = next((re.search(r"AREA # (\d{6})", x) for x in r if "AREA # " in x), None)
        if m: ub, cab = m.group(1), None; out[ub] = [0, 0]; continue
        if any(x.startswith("RESUMEN") for x in r): break
        if ub is None: continue
        if "Total" in r and cab is None: cab = r; continue
        e = next((re.match(r"De (\d+) (a|años)", x) for x in r[:3] if x.startswith("De ")), None)
        if e and cab and int(e.group(1)) >= desde:
            out[ub][0] += sum(num(x) for x, c in zip(r, cab) if any(c.startswith(g) for g in categorias)); out[ub][1] += num(r[cab.index("Total")])
    o = pd.DataFrame(out, index=["num", "den"]).T; o.index.name = "UBIGEO"; return 100 * o.num / o.den

def pobreza():
    f = DIR / "pobreza_anexo.xlsx"
    if not f.exists(): f.write_bytes(requests.get("https://cdn.www.gob.pe/uploads/document/file/3340937/Anexo%20Estad%C3%ADstico.xlsx", timeout=120).content)
    a = pd.read_excel(f, sheet_name="Anexo2", header=None, dtype={0: str}); a = a[a[0].astype(str).str.fullmatch(r"\d{6}") & ~a[0].astype(str).str.endswith("00")]
    return pd.Series((a[4].astype(float) + a[5].astype(float)).values / 2, index=pd.Index(a[0], name="UBIGEO"), name="pobreza")
if __name__ == "__main__":
    L = lambda n, item, var, **k: consulta(n, "AreaList", ITEM=item, VARIABLE=var, OUTPUT="Distrito", TOTCOL="on", **k)
    C = lambda n, fila, col: consulta(n, "CrossTab", ITEM="CRUCPOB", ROW=fila, COLUMN=col, CONTROL="", AREABREAK="Distrito", PERCENT="", TOTROW="on", TOTCOL="on")
    PART = "Vivienda.TIPOVIV <= 8"
    trabajos = {"rural": lambda: L("rural", "AREAPOB", "Poblacio.PAREA"), "lengua": lambda: L("lengua", "AREAPOB", "Poblacio.C5P11"), "sis": lambda: L("sis", "AREAPOB", "Poblacio.C5P81"),
                "agua": lambda: L("agua", "AREAVIV", "Vivienda.C2P6", UNIVERSE=PART), "desague": lambda: L("desague", "AREAVIV", "Vivienda.C2P10", UNIVERSE=PART), "luz": lambda: L("luz", "AREAVIV", "Vivienda.C2P11", UNIVERSE=PART),
                "internet": lambda: L("internet", "AREAHOG", "Hogar.C3P213", UNIVERSE=PART),
                "leer": lambda: C("leer", "Poblacio.EDQUINQ", "Poblacio.C5P12"), "nivel": lambda: C("nivel", "Poblacio.EDQUINQ", "Poblacio.C5P13NIV")}
    for k in sys.argv[1:] or trabajos: trabajos[k](); print("ok", k, flush=True)
    if len(sys.argv) > 1: raise SystemExit
    no = ["Castellano", "Portugués", "Otra lengua extranjera", "Lengua de señas peruanas", "No escucha, ni habla", "No sabe / No responde"]
    T = {k: tabla(k) for k in ("rural", "lengua", "sis", "agua", "desague", "luz", "internet")}; assert int(T["rural"].values.sum()) == 29381884   # población censada oficial
    o = pd.DataFrame({"pct_rural": pct(T["rural"], ["Rural censal"]), "pct_lengua_indigena": pct(T["lengua"], [c for c in T["lengua"] if c not in no]),
                      "pct_analfabetismo": cruce("leer", 15, ["No sabe"]), "pct_superior": cruce("nivel", 25, ["Superior", "Maestr"]), "pct_sis": pct(T["sis"], ["Sí, afiliado al SIS"]),
                      "pct_viv_sin_agua_red": 100 - pct(T["agua"], T["agua"].columns[:2]), "pct_viv_sin_desague_red": 100 - pct(T["desague"], T["desague"].columns[:2]),
                      "pct_viv_sin_electricidad_red": pct(T["luz"], ["No tiene alumbrado eléctrico"]), "pct_hog_internet": pct(T["internet"], ["Sí tiene conexión a internet"]), "pobreza": pobreza()})
    o.reset_index().to_parquet(CKPT / "cov_inei.parquet"); print(len(o), "distritos | sin dato:", int(o.isna().sum().sum()))
