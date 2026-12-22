#!/bin/bash
# Corre el estudio completo en local. Los pasos 04 a 08 son independientes entre sí.
set -e
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # el paralelismo va por procesos
cd "$(dirname "$0")"
[ -d .venv ] || { uv venv --python 3.11 .venv; uv pip install --python .venv/bin/python -r requirements.txt; }
for s in 01_descargar_endes 00_censo_inei 00_embeddings 02_preparar 03_modelos 04_salidas 05_conglomerados 06_sensibilidad 07_espacial 08_temporal 09_figura_aporte; do echo "== $s"; .venv/bin/python $s.py; done
