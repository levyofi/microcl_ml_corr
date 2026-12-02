# Scenario 3: Judean Desert Habitat (Tzeelim)

Local microclimate correction for loggers placed under a desert bush and on a desert rock
at the Tzeelim site in the Judean Desert.
Desert environments have high daily meteorological consistency,
making them the easiest habitat for the correction models.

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
source(system.file("examples", "scenario_3_desert_single_logger", "run_scenario_3.R", package = "microclCorr"))

# 2. (Optional) Generate diagnostic figures (requires ggplot2, gridExtra, ggpubr, cowplot)
source(system.file("examples", "scenario_3_desert_single_logger", "plot_scenario_3.R", package = "microclCorr"))
```

## Input

| File | Description |
|------|-------------|
| `desert_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for the Tzeelim desert site |

## Outputs

| File | Description |
|------|-------------|
| `results/` | Per-microhabitat CSV with RMSE before and after correction |
| `prediction_examples_desert.png` | 96-hour observed vs. corrected predictions (held-out test weeks) |
| `residual_histogram_desert.png` | Prediction-error histograms before and after correction (held-out test weeks) |
| `scenario_3_report.md` | Full results report |

## Key result

Average RMSE reduced from ~7.6 °C (NicheMapR baseline) to 1.93 °C with RF (74.2%) and 2.02 °C with LSTM (72.8%).
LSTM is slightly better on Rock; RF is better on Bush. To find the minimum training days needed,
use `find_min_training_days()` in `examples_utility_functions.R`.
