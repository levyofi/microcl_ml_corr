# Scenario 5: Beach Habitat — Specialized (Location-Specific) Models

Separate models are trained per coastal location (Ashkelon, Range 24, Rosh HaNikra)
and tested on the logger sites within each location.

**Comparisons:**
- Scenario 2 (single logger, Ashkelon 15 m): RF RMSE = 3.06 °C, 62.6%, ~1,405 train rows.
- Scenario 4 (pooled, all 7 loggers): RF avg RMSE = 0.875 °C, 89.7%, 13,988 train rows.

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
source(system.file("examples", "scenario_5_beach_specialized", "run_scenario_5.R", package = "microclCorr"))
```

## Input

| File | Description |
|------|-------------|
| `Beach_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for all beach sites |
| `beach_splits.csv` | Pre-defined train/validation/test block indices shared across scenarios 4 and 5 |

## Sample sizes per location

| Location | Train rows | Validation rows |
|----------|------------|-----------------|
| Ashkelon | 4,631 | 1,343 |
| Range_24 | 4,464 | 1,308 |
| Rosh_HaNikra | 4,893 | 1,559 |

## Outputs

| File | Description |
|------|-------------|
| `results/beach_specialized_results.csv` | Per-site RMSE and improvement % |
| `scenario_5_report.md` | Summary report with per-location tables |

## Key result

RF avg ~0.84 °C (~90% improvement) — matches the fully pooled model (Scenario 4, 0.875 °C)
while using only ~1/3 of the training data. Substantially outperforms the single-logger
baseline (Scenario 2, 3.06 °C) but uses ~3× more data per location.
