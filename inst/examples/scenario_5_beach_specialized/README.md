# Scenario 5: Beach Habitat — Specialized (Location-Specific) Models

Separate models are trained per coastal location (Ashkelon, Range 24, Rosh HaNikra)
and tested on the logger sites within each location.

**Comparisons:**
- Scenario 2 (single logger, Ashkelon 15 m): RF RMSE = 1.46 °C, 87.8%, 1,528 train rows.
- Scenario 4 (pooled, all 7 loggers): RF avg RMSE = 2.00 °C, 78.5%, 10,227 train rows.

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
# 1. Run the ML pipeline (trains models, evaluates correction, saves results)
source(system.file("examples", "scenario_5_beach_specialized", "run_scenario_5.R", package = "microclCorr"))

# 2. (Optional) Generate diagnostic figures (requires ggplot2, gridExtra, ggpubr, cowplot)
source(system.file("examples", "scenario_5_beach_specialized", "plot_scenario_5.R", package = "microclCorr"))
```

The figures are saved next to the `results/` folder that step 1 creates, so run both steps from the same working directory.

## Input

| File | Description |
|------|-------------|
| `Beach_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for all beach sites |

The data are split inside the script with `stratified_split_train_val_test()`: whole 7-day
blocks are held out, drawn separately for each beach location (`stratify_col = "location"`), so
all loggers at a location share the same test weeks. Scenarios 4, 5 and 8 use the same call and
seed, so all three are tested on the same rows.

## Sample sizes per location

| Location | Train rows | Validation rows |
|----------|------------|-----------------|
| Ashkelon | 3,865 | 415 |
| Range_24 | 3,120 | 336 |
| Rosh_HaNikra | 3,242 | 652 |

## Outputs

| File | Description |
|------|-------------|
| `results/beach_specialized_results.csv` | Per-site RMSE and improvement % |
| `scenario_5_report.md` | Summary report with per-location tables |

## Key result

RF avg 2.17 °C (76.6% improvement) and LSTM 1.96 °C (79.0%) — within about 0.2 °C of the fully
pooled model (Scenario 4, 2.00 °C RF and 1.80 °C LSTM) while using only ~1/3 of the training data.
The single-logger baseline (Scenario 2, 1.46 °C) is tested on different held-out weeks, so it is
not directly comparable.
