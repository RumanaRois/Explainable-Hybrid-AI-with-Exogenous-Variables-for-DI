# Explainable Hybrid AI with Exogenous Variables for Three-hourly Discomfort Index Forecasting (v2.0.0)

Code for the manuscript by R. N. Kowbi, M. M. H. Khan and R. Rois (Jahangirnagar University; Bangladesh Meteorological Department).

## What is new in v2.0.0 (revision)
- **Strictly causal evaluation:** every forecast for time *t* is issued at *t* − 1 and uses only DI lags, exogenous variables observed at *t* − 1 and calendar terms (scenario `B`). Exogenous variables valid at *t* (scenario `A`) are used only as a perfect-prognosis upper bound.
- **17 frugal benchmarks** following the FrugalCast model families (climatology, smart persistence, CLIPER, SES, Holt–Winters, Theta, AR, ARMA, periodic AR, kNN analogues, ELM) plus OLS/Ridge/Lasso-X, ELM-X, LightGBM-X and Ridge-X–SARIMA (`src/frugal.py`).
- **Wall-clock training and inference time** recorded for every model.

## Structure
| File | Purpose |
|---|---|
| `src/prep.py` | data loading, causal design matrix (`A` perfect prognosis, `B` strictly causal), metrics |
| `src/bench.py` | 82 configurations: `python src/bench.py <raw\|stl> <A\|B> <group> [1 = skip TBATS]` |
| `src/frugal.py` | frugal benchmarks: `python src/frugal.py <A\|B>` |
| `src/analyse.py` | metrics, Diebold–Mariano tests, categorical skill, conformal intervals, Fig. 5 |
| `src/xai.py` | TreeSHAP (XGBX) and expected-gradients SHAP (GRUX), Figs 6–7, Supp. Fig. S2 |
| `src/values.py` | every number quoted in the manuscript (`out/values.json`) |
| `src/flow.py` | workflow diagram (Fig. 3) |
| `run_all.sh` | runs the complete pipeline (≈ 30–60 min on a 2-core CPU) |

## Data
The BMD three-hourly observations are not redistributed. They are available from the Bangladesh Meteorological Department on request. Place `DI_data.xlsx` (columns `DateTime, Season, Temperature, Humidity, DI, Rainfall, Atmosphere, Cloud, Wind`) in the repository root, or set `DI_DATA=/path/to/file.xlsx`.

## Installation and use
```bash
pip install -r requirements.txt
./run_all.sh
```
Random seeds are fixed at 42. Timings depend on hardware.

`forecasts/test_forecasts_causal.csv` contains the test-period forecasts (20 Jun 2023 – 31 Oct 2025) of all 82 configurations, the 17 frugal benchmarks and the two references under the strictly causal protocol (observations are not included).

## Licence
MIT. Please cite the article and the Zenodo archive (see `CITATION.cff`).
