# Beyond Average Prices: replication package

Code, data and results for Nikolaus Taylor, *Beyond Average Prices: Data-Center Load Growth and Local Electricity-Price Risk* (Master's research paper, December 2026). Every estimate in the paper comes from analysis run `20260929T030053973839Z`. This repository holds that run's inputs and outputs, and the code that reproduces it.

## Rerunning the results

You need Python 3.10 or later with pandas, numpy, scipy, statsmodels and patsy:

```
pip install pandas numpy scipy statsmodels patsy
python run_replication.py
```

A rerun takes about a minute and needs no network access. New results are written to `outputs/reruns/<timestamp>/`. A rerun on December 31, 2026 reproduced every coefficient, standard error and p-value in `outputs/20260929T030053973839Z/` to within 1e-11.

`LMP_Bitcoin_Controls_Spyder.py` is the estimation script, unchanged from the version that produced the run. `run_replication.py` only points the script's folder settings at this repository and turns off its Bitcoin download, so it uses the saved snapshot. To run the script directly in Spyder (F5), edit the folder settings at its top instead.

## Contents

| Path | What it is |
|---|---|
| `LMP_All_In_One_Spyder.py` | Downloads the prices, weather and gas data and saves them as the input files in `data/site_inputs/` |
| `LMP_Bitcoin_Controls_Spyder.py` | Estimation: interrupted time series of the mean basis, residual moments and tail frequencies, under five control specifications (primary: `hashprice_interaction`) |
| `Export_Bitcoin_Results_For_Review.py` | Builds the review export of a finished run |
| `run_replication.py` | Reruns the estimation from this repository |
| `data/site_inputs/{massena,rockdale,nautilus}/` | Hourly prices, hourly weather, daily Henry Hub gas prices and node mapping for each case. Each folder has its `manifest.json` and column-type files |
| `data/site_inputs/nautilus/pjm_candidate_routes.json` | The PJM pricing nodes used: `SUSQUEHA24 KV UNIT01` (ID 50654) and `SUSQUEHA24 KV UNIT02` (ID 50655), called `SUSQUEHANNA_PNODE_1` and `_2` in the results, with the PPL zone (ID 51299) as benchmark |
| `data/bitcoin/` | The Coin Metrics BTC snapshot the run used (SHA-256 `06495ff8…46c3`, downloaded 2026-09-29) |
| `outputs/20260929T030053973839Z/` | The run's results tables, coefficient covariances and run manifest |
| `paper/` | The paper (PDF) and its LaTeX source and bibliography |
| `legacy/` | Earlier versions of the download and analysis code (see below) |

## Data sources

| Case | Prices | Benchmark | Weather station | Inputs retrieved (UTC) |
|---|---|---|---|---|
| Massena, NY (NYISO) | Real-time integrated hourly LBMP, NYISO public archive | NORTH zone | Massena International Airport (NOAA ISD 72622394725) | 2026-09-22 |
| Rockdale, TX (ERCOT) | Real-time settlement point prices, 15-minute intervals averaged to hours | HB_SOUTH | Cameron Municipal Airport (72103400351), backup station for missing hours | 2026-09-22 |
| Susquehanna, PA (PJM) | Real-time hourly LMP via GridStatus.io | PPL zone | Wilkes-Barre/Scranton International Airport (72513014777) | 2026-09-22 |

Gas prices are the Henry Hub daily spot price (EIA series DHHNGSP, via FRED). Bitcoin network data are from the Coin Metrics community dataset (https://github.com/coinmetrics/data), which is licensed CC BY-NC 4.0. That license covers the copy in `data/bitcoin/`.

## How the inputs were built

`LMP_All_In_One_Spyder.py` built the files in `data/site_inputs/` on 2026-09-22. Run in its default `full` mode, it downloads each site's prices (NYISO public archives, ERCOT public annual workbooks, and PJM through GridStatus.io), NOAA weather and Henry Hub gas prices, then writes them in exactly this format. Each folder's `manifest.json` records the site settings; the script names its folders `<site>_<token>`, where the token is a hash of those settings (`massena_9afba28e…`, `rockdale_9c8ee541…`, `nautilus_7ed22ab2…`), and those tokens match the manifests here.

Rerunning it is not needed to reproduce the results, and it would download current data rather than these copies; provider revisions after September 2026 could change some values. The PJM download needs a GridStatus.io API key in the `GRIDSTATUS_API_KEY` environment variable. The ERCOT download uses the `gridstatus` package, version 0.36.0. No keys are stored in this repository.

`legacy/` holds the scripts this pipeline grew out of: `massena_end_to_end_nodal_volatility.py` (the original Massena study, including the Coin Metrics hashprice calculations), `multi_iso_data_center_study.py` (the first ERCOT and PJM extension), and `LMP_Analyze_Existing_Data.py` (the weather-and-gas analysis of these inputs that `LMP_Bitcoin_Controls_Spyder.py` extends with Bitcoin controls).

## Notes

- Folder paths inside the manifests and output tables were shortened to `~\...` to remove a local username. No values were changed.
- The run manifest's `code_sha256` is empty because the script was run from Spyder. The commit hash of this repository identifies the code instead.
- The estimates describe how each local price difference behaved around the facilities' start dates. They are not causal effects of the facilities; the paper's Limitations section explains why.
