#!/bin/bash
# Reproduces all results (strictly causal protocol). Place DI_data.xlsx (BMD data) in this folder.
set -e
mkdir -p out fig logs
for g in SARIMAX naive DT RF XGB SVR ANN LSTM GRU FP SX-DT SX-RF SX-XGB SX-SVR SX-ANN SX-LSTM SX-GRU SX-FP; do
  for t in raw stl; do [ "$t$g" = "stlnaive" ] && continue; python3 src/bench.py $t B $g | tee logs/${t}_B_$g.log; done
done
python3 src/bench.py raw A XGB 1     # perfect-prognosis XGBX for the SHAP comparison
python3 src/frugal.py B; python3 src/frugal.py A
python3 src/analyse.py; python3 src/xai.py; python3 src/values.py; python3 src/flow.py
