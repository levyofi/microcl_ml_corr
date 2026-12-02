# Scenario 1: Mediterranean Valley Habitat (Harod)

Local microclimate correction for a single logger in a Mediterranean valley.
A Random Forest and an LSTM model are each trained on logger data from the Harod site
and used to correct NicheMapR temperature predictions.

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
source(system.file("examples", "scenario_1_valley_single_logger", "run_scenario_1.R", package = "microclCorr"))

# 2. (Optional) Generate diagnostic figures (requires ggplot2, gridExtra, ggpubr, cowplot)
source(system.file("examples", "scenario_1_valley_single_logger", "plot_scenario_1.R", package = "microclCorr"))
```

## Input

| File | Description |
|------|-------------|
| `Harod_dataset.csv` | Pre-aligned logger + NicheMapR data for the Harod valley site |

## Outputs

| File | Description |
|------|-------------|
| `results/` | Per-microhabitat CSV with RMSE before and after correction |
| `prediction_examples_valley.png` | 96-hour observed vs. corrected predictions (held-out test week) |
| `residual_histogram_valley.png` | Prediction-error histograms before and after correction (held-out test week) |
| `scenario_1_report.md` | Full results report |

## Key result

Average RMSE across microhabitats reduced from 7.25 °C (NicheMapR) to 2.36 °C (RF, 60.5%)
and 2.20 °C (LSTM, 61.3%). LSTM is slightly better on Sun and Shade; RF is slightly better on Air.
To explore how many days of data are needed, use `find_min_training_days()` in `examples_utility_functions.R`.
