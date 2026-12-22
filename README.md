# Anemia infantil por distrito en el Perú: ENDES y AlphaEarth

Code for *When do satellite embeddings help? AlphaEarth in Fay–Herriot models of childhood anemia across the districts of Peru, 2017–2024*, by Elmer Andres Collanqui Casapia.

Todo corre en CPU; no hace falta GPU, R ni cuenta de Earth Engine. Requiere [uv](https://docs.astral.sh/uv/).

```bash
./correr_todo.sh
```

| Script | Qué hace |
|---|---|
| `00_censo_inei.py` | Pobreza 2018 y Censo 2017 desde las fuentes oficiales del INEI |
| `00_embeddings.py` | Media distrital anual de AlphaEarth, 2017–2024 |
| `01_descargar_endes.py` | Baja ENDES 2017–2024 del INEI |
| `02_preparar.py` | Armoniza niños, marco de conglomerados con estratos y covariables |
| `03_modelos.py` | Fay-Herriot, RF, GBM y validación por departamento |
| `04_salidas.py` | Estimaciones distritales y mapas (PNG de 400 ppp y PDF) |
| `05_conglomerados.py` | Prueba por conglomerado (se omite sin `emb_cong_*`) |
| `06_sensibilidad.py` | Sin estratos, criterio OMS 2024 y sin ajuste por altitud |
| `07_espacial.py` | Fay-Herriot espacial (SAR) frente al básico |
| `08_temporal.py` | Ajusta solo con 2017–2022 y predice 2023–2024 |
| `09_figura_aporte.py` | Figura del aporte de AlphaEarth por modelo y covariables |

`particiones.py` estima dentro de cada entrenamiento todo lo que se aprende de los datos (medianas, escalas, componentes principales, varianzas y pesos). `validacion.py` tiene la validación compartida; `espacial.py`, el modelo espacial; `fay_herriot.py` sustituye al paquete `sae` de R; `comun.py`, rutas y parámetros. `anemia_local.ipynb` muestra los resultados guardados en `salidas/`.

## Datos
- `datos/raw`: ENDES, tablas del INEI y límites distritales; se descargan al correr.
- `datos/ckpt/emb_distrito_20*` y `cov_inei`: se incluyen para ahorrar tiempo; los regeneran los scripts `00_`.
- `datos/ckpt/cov_*` (altitud, pendiente, densidad, luces, acceso): calculadas en Google Earth Engine; los scripts no las regeneran.
- Los embeddings por conglomerado no se publican porque llevan coordenadas.

## Fuentes
- ENDES 2017–2024, [Mapa de pobreza 2018](https://www.gob.pe/institucion/inei/informes-publicaciones/3204872-mapa-de-pobreza-provincial-y-distrital-2018) y [Censos Nacionales 2017 (REDATAM)](https://censos2017.inei.gob.pe/redatam/), INEI. La pobreza es el punto medio del intervalo de confianza del 95 % publicado.
- The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind. Copia pública (CC-BY 4.0) en [Source Cooperative](https://source.coop/tge-labs/aef).
- SRTM, GPWv4, VIIRS y Malaria Atlas Project, vía Google Earth Engine.
- Límites: `juaneladio/peru-geojson`.
