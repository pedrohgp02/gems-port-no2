#!/bin/zsh
# reruns the whole pipeline after the download, steps 02 to 10 in order, about 40 minutes on the full year
# step 01 (the GEMS download) runs on its own first, it takes hours and the server only answers from the institution's network
# 02 and 03 only run when their output is missing, since 02 chews through a 394 MB excel file and 03 asks geocoding servers
# usage  zsh pipeline/run_all.sh            every downloaded month
#        zsh pipeline/run_all.sh 202407     just July

# stop at the first step that fails, so a broken step never feeds stale tables to the next one
set -e
cd "$(dirname "$0")"
# the python that runs every step, python3.10 from the PATH unless you set PYTHON to something else
PY=${PYTHON:-python3.10}
[ -f ../data/airkorea_hourly_2024.parquet ] || $PY 02_airkorea_to_parquet.py
[ -f ../data/airkorea_stations_geo.parquet ] || $PY 03_station_coords.py
$PY 04_station_features.py
$PY 04b_port_features.py
$PY 05_met_openmeteo.py "$@"
$PY 06_colocate.py "$@"
$PY 07_compare.py
$PY 08_methods.py
$PY 09_model.py
$PY 10_seasons.py
echo "done, figures are in figures/pipeline and tables in data"
