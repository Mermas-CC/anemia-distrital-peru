# Anemia infantil por distrito en el Perú: ENDES y AlphaEarth

Código del estudio «¿Cuándo ayudan los embeddings satelitales? AlphaEarth en modelos Fay–Herriot para la anemia infantil por distrito en el Perú, 2017–2024», de Elmer Andres Collanqui Casapia. Todo corre en CPU; no hace falta GPU ni R. Requiere [uv](https://docs.astral.sh/uv/).

```bash
./correr_todo.sh
```

| Script | Qué hace | Celdas del notebook |
|---|---|---|
| `01_descargar_endes.py` | Baja ENDES 2017–2024 del INEI | 3.1 |
| `02_preparar.py` | Armoniza niños, estimación directa, PCA, covariables | 3.2, 5.1, 6.1, 6.5 |
| `03_modelos.py` | Fay-Herriot, RF, GBM y validación por departamento | 6.2, 6.3, 6.6 |
| `04_salidas.py` | CSV distrital y mapas | 7.1, 7.2 |
| `05_conglomerados.py` | Prueba por conglomerado | 6.4 |
| `06_sensibilidad.py` | Controles de ubicación y criterio OMS 2024 | 8.1 |
| `07_espacial.py` | Fay-Herriot espacial (SAR) frente al básico | nuevo |
| `08_temporal.py` | Ajusta con 2017–2022 y predice 2023–2024 (usa las matrices que genera 07) | nuevo |

`espacial.py` contiene el modelo espacial. En 08, los embeddings distritales son la media 2017–2024, así que la prueba no es estrictamente prospectiva; para eso habría que recalcularlos solo hasta 2022 en Earth Engine.

`fay_herriot.py` sustituye al paquete `sae` de R. `comun.py` tiene las rutas y parámetros; `validacion.py`, la validación compartida.

## Datos
- `datos/raw`: ENDES y límites distritales (`juaneladio/peru-geojson`).
- `datos/ckpt/emb_*` y `cov_*`: embeddings AlphaEarth, covariables, pobreza y censo, calculados antes en Google Earth Engine o tomados de repositorios públicos. **No los borres:** los scripts no los regeneran. Los embeddings por conglomerado (`emb_cong_*`, que usa solo el paso 05) no se incluyen en el repositorio porque llevan coordenadas; sin ellos, ese paso se omite.
- `salidas`: resultados.

## Cuándo hay que volver a la nube
- **Earth Engine** (celdas 4.1 a 4.3): solo para cambiar años, el buffer de los conglomerados o añadir capas satelitales. El cálculo ocurre en los servidores de Google y pide iniciar sesión; se puede lanzar desde Colab o desde un equipo local.
- **GPU:** ningún paso actual la usa.

## Notebook
`anemia_local.ipynb` muestra todos los resultados. Se abre con `.venv/bin/jupyter lab anemia_local.ipynb`.

## Fuentes
- ENDES 2017–2024, INEI.
- AlphaEarth Foundations, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` (Google y Google DeepMind).
- SRTM, GPWv4, VIIRS y Malaria Atlas Project, vía Google Earth Engine.
- Pobreza 2018: `calderonsamuel/perupobreza2018`. Censo 2017: `ulisesrodas/censosperu`. Límites: `juaneladio/peru-geojson`.
