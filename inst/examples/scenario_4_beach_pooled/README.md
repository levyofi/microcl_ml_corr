# Scenario 4: Beach Habitat — Pooled Spatial Generalization

A single unified model is trained on all 7 beach logger sites combined (10,227 train rows)
and evaluated on each individual site.

**Comparison — Scenario 2 (single logger):** RF RMSE = 1.46 °C, 87.8% improvement, 1,528 train rows.
The pooled model uses ~7× more data and is tested on different held-out weeks, so the two are
not directly comparable (see Scenario 8).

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
source(system.file("examples", "scenario_4_beach_pooled", "run_scenario_4.R", package = "microclCorr"))
```

## Input

| File | Description |
|------|-------------|
| `Beach_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for all beach sites |

The data are split inside the script with `stratified_split_train_val_test()`: whole 7-day
blocks are held out, drawn separately for each beach location (`stratify_col = "location"`), so
all loggers at a location share the same test weeks. Scenarios 4, 5 and 8 use the same call and
seed, so all three are tested on the same rows.

## Sample sizes

| Split | Rows |
|-------|------|
| Train | 10,227 |
| Validation | 1,403 |
| Test | 2,704 |

## Outputs

| File | Description |
|------|-------------|
| `results/beach_pooled_results.csv` | Per-site RMSE and improvement % |
| `scenario_4_report.md` | Summary report with aggregated and per-site tables |

## Key result

RF avg RMSE = 2.00 °C (78.5% improvement) and LSTM 1.80 °C (80.6%), on weeks that no logger at
the same location was trained on. Slightly more accurate than the specialized per-location models
in Scenario 5 (2.17 °C avg RF, 1.96 °C avg LSTM), so a single pooled model is sufficient.
