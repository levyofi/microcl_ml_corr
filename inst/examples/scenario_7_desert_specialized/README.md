# Scenario 7: Judean Desert — Specialized (Location-Specific) Models

Separate models are trained per desert region (Mishmar, Tzeelim) and tested on local sites,
with results aggregated by microhabitat type.

**Comparisons:**
- Scenario 3 (single loggers): RF RMSE = 1.93 °C, 74.2%, 262 and 1,757 train rows for its two loggers.
- Scenario 6 (pooled, all 48 loggers): RF avg 2.09 °C, 73.9%, 88,581 train rows.

## Prerequisites

This scenario trains and evaluates an LSTM neural network in addition to Random Forest.
Running LSTM models requires Python with TensorFlow and Keras, as well as the R packages `reticulate`, `tensorflow`, and `keras3`.

It is not good practice to install software packages automatically without explicit user instruction. Before running this scenario for the first time, install and configure the required environment by running:

```r
library(microclCorr)
setup_tensorflow()
```

`setup_tensorflow()` detects an existing Python environment with TensorFlow or, after asking for confirmation, installs the required packages into a dedicated virtual environment (`microcl_env`). Requires Python 3 (>= 3.9) to be installed (e.g. from python.org on Windows; on Debian or Ubuntu, also `python3-venv`).

## Run

Once TensorFlow is configured, run the scenario:

```r
source(system.file("examples", "scenario_7_desert_specialized", "run_scenario_7.R", package = "microclCorr"))
```

## Input

| File | Description |
|------|-------------|
| `desert_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for all 48 desert sites |

The data are split inside the script with `stratified_split_train_val_test()`: whole 7-day
blocks are held out, drawn separately for each deployment season (`stratify_col = "Season"`), so
all 48 loggers share the same test weeks. Scenarios 6 and 7 use the same call and seed, so both
are tested on the same rows.

## Sample sizes per region

| Region | Train rows | Validation rows |
|--------|------------|-----------------|
| Mishmar | 46,303 | 6,806 |
| Tzeelim | 42,278 | 6,254 |

## Outputs

| File | Description |
|------|-------------|
| `results/desert_specialized_results.csv` | Per-site RMSE and improvement % |
| `scenario_7_report.md` | Summary report per region and microhabitat |

## Key result

RF avg 2.09 °C (73.9% improvement) and LSTM 2.02 °C (74.8%) — matches the fully pooled model
(Scenario 6, 2.09 °C RF and 2.02 °C LSTM), confirming that region-specific specialisation adds no
benefit in the desert. The single-logger baseline (Scenario 3, 1.93 °C) is tested on different held-out weeks,
so it is not directly comparable.
