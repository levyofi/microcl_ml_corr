# Scenario 6: Judean Desert — Pooled Spatial Generalization

A single unified model is trained on all 48 desert logger sites combined (88,581 train rows)
and tested on each individual site, with results aggregated by region and microhabitat.

**Comparison — Scenario 3 (single loggers):** RF RMSE = 1.93 °C, 74.2% improvement,
262 and 1,757 train rows for its two loggers. The pooled model uses far more data and is tested on
different held-out weeks, so the two are not directly comparable.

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
source(system.file("examples", "scenario_6_desert_pooled", "run_scenario_6.R", package = "microclCorr"))

# 2. (Optional) Generate diagnostic figures (requires ggplot2, gridExtra, ggpubr, cowplot)
source(system.file("examples", "scenario_6_desert_pooled", "plot_scenario_6.R", package = "microclCorr"))
```

The figures are saved next to the `results/` folder that step 1 creates, so run both steps from the same working directory.

## Input

| File | Description |
|------|-------------|
| `desert_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for all 48 desert sites |

The data are split inside the script with `stratified_split_train_val_test()`: whole 7-day
blocks are held out, drawn separately for each deployment season (`stratify_col = "Season"`), so
all 48 loggers share the same test weeks. Scenarios 6 and 7 use the same call and seed, so both
are tested on the same rows.

## Sample sizes

| Split | Rows |
|-------|------|
| Train | 88,581 |
| Validation | 13,060 |
| Test | 20,976 |

## Outputs

| File | Description |
|------|-------------|
| `results/desert_pooled_results.csv` | Per-site RMSE and improvement % |
| `scenario_6_report.md` | Summary report aggregated by region and microhabitat |

## Key result

RF avg 2.09 °C (73.9% improvement) and LSTM 2.02 °C (74.6%), on weeks that no desert logger was
trained on. Matches the specialized per-region models in Scenario 7 (2.09 °C avg RF, 2.02 °C avg
LSTM), confirming that one pooled model suffices across the full Judean Desert.
