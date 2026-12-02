# microclCorr — Examples

This folder contains ready-to-run R scripts that demonstrate every step of the
`microclCorr` pipeline, from raw CSV files to corrected microclimate predictions.

---

## Before you start — what does the pipeline do?

NicheMapR is a physical model that predicts local microclimate temperatures.
It is not perfect: there is always a gap between its prediction and what a
temperature logger actually measured. This gap is called the **residual**:

```
residual = measured temperature − NicheMapR prediction
```

`microclCorr` trains a machine learning model to predict that residual.
The corrected temperature is then:

```
corrected temperature = NicheMapR prediction + predicted residual
```

Two model types are compared in every scenario:

| Model | Description |
|-------|-------------|
| **Random Forest (RF)** | An ensemble of decision trees. Fast, robust, and works without data normalisation. |
| **LSTM** | A neural network designed for time-series data. Looks at the past 2 hours of measurements to predict the current residual. |

Accuracy is measured by **RMSE** (Root Mean Squared Error, in °C). Lower RMSE = smaller average error. **Improvement %** = how much the model reduced the original NicheMapR error.

---

## Folder structure

```
examples/
├── README.md                      ← this file
├── examples_utility_functions.R  ← shared helper functions (loaded automatically)
│
├── preprocessing_examples/        ← Step 0: prepare your own CSV files
│   ├── README.md
│   ├── preprocessing_single_logger.R
│   ├── preprocessing_multiple_loggers.R
│   └── data/                      ← example input CSVs
│
├── scenario_1_valley_single_logger/             ← Single logger, Mediterranean valley
├── scenario_2_beach_single_logger/              ← Single logger, coastal beach
├── scenario_3_desert_single_logger/             ← Single logger, Judean desert
├── scenario_4_beach_pooled/       ← All beach loggers pooled into one model
├── scenario_5_beach_specialized/  ← One model per coastal location
├── scenario_6_desert_pooled/      ← All 48 desert loggers pooled
├── scenario_7_desert_specialized/ ← One model per desert region
└── scenario_8_zero_shot_transfer/ ← Apply a model to a site with no local data
```

Each scenario folder contains:
- `run_scenario_N.R` — the script to run
- `results/` — CSV files with RMSE results
- `scenario_N_report.md` — summary report with tables
- `README.md` — description, sample sizes, and comparison with related scenarios

---

## Prerequisites for LSTM Scenarios

Scenarios 1 through 7 compare Random Forest with an LSTM neural network.
Running LSTM models requires Python with TensorFlow and Keras, as well as the R packages `reticulate`, `tensorflow`, and `keras3`.

It is not good practice to install software packages automatically without the user's explicit action. Before running any LSTM scenario for the first time, install and configure the required environment by running:

```r
library(microclCorr)
setup_tensorflow()
```

`setup_tensorflow()` detects an existing Python environment with TensorFlow or, after asking for confirmation, installs the required packages into a dedicated virtual environment (`microcl_env`). Requires Python 3 (>= 3.9) to be installed (e.g. from python.org on Windows; on Debian or Ubuntu, also `python3-venv`).

*(Note: Preprocessing examples and Scenario 8 use Random Forest only and do not require TensorFlow.)*

---

## How to run a scenario

Open any `run_scenario_N.R` file in RStudio and click **Source**, or run from your R session:

```r
source(system.file("examples", "scenario_1_valley_single_logger", "run_scenario_1.R", package = "microclCorr"))
```

All input data is located automatically via `get_example_data()` (which checks bundled package files, local project paths, or downloads on demand if needed). Results are written to the `results/` subfolder of each scenario.

---

## Which scenario should I start with?

The scenarios in this folder correspond directly to the **4 Examples** presented in the main text of the accompanying paper:

| Scenario / Script | Paper Example | What it answers |
|----------|---------------|----------------|
| **preprocessing_examples** | — | How do I prepare my own logger CSV before using this package? |
| **1 — Valley** | **Example 1** | How well does local correction work? How much data do I need? |
| **2 — Beach** | — | Same as Scenario 1, but for a coastal site (harder to correct). |
| **3 — Desert** | — | Same as Scenario 1, but for a desert site (very easy to correct). |
| **4 — Beach Pooled** | **Example 2** | Does pooling all loggers into one model improve things? |
| **5 — Beach Specialized** | — | Does training one model per location beat the pooled model? |
| **6 — Desert Pooled** | — | Same as Scenario 4, but for 48 desert loggers. |
| **7 — Desert Specialized** | **Example 3** | Same as Scenario 5, but per desert region. |
| **8 — Zero-Shot Transfer** | **Example 4** | Can I correct a new site where no logger data exists? |

**Recommended reading order:** preprocessing → 1 → 4 → 8.
Scenarios 2, 3, 5, 6, 7 follow the same pattern as 1 and 4.

---

## Key findings across scenarios

All values use each scenario's full training set and are measured on its held-out test weeks. RMSE in °C; lower is better.

| Scenario | RF RMSE | RF improvement | LSTM RMSE | LSTM improvement |
|----------|---------|---------------|-----------|-----------------|
| 1 — Valley (single logger, avg across microhabitats) | 2.36 | 61% | 2.20 | 61% |
| 2 — Beach (single logger) | 1.46 | 88% | 1.13 | 91% |
| 3 — Desert (single logger, avg across microhabitats) | 1.93 | 74% | 2.02 | 73% |
| 4 — Beach Pooled (10,227 train rows) | 2.00 | 79% | 1.80 | 81% |
| 5 — Beach Specialized (3,120–3,865 rows/location) | 2.17 | 77% | 1.96 | 79% |
| 6 — Desert Pooled (88,581 train rows) | 2.09 | 74% | 2.02 | 75% |
| 7 — Desert Specialized (42k–46k rows/region) | 2.09 | 74% | 2.02 | 75% |
| 8 — Zero-Shot (no local data) | 2.65 | 73% | — | — (RF only; see note) |

RF and LSTM perform similarly in every scenario where both were trained (1–7).
Scenarios 4–8 hold out whole weeks shared by all loggers at a location, so their
results are not directly comparable with the single-logger scenarios (1–3), which
are tested on different weeks. Scenario 8 shows that even without any local data,
a model trained on nearby sites still reduces NicheMapR error by ~73%.

> **Note — Scenario 8 (Zero-Shot):** only Random Forest is tested. The
> zero-shot experiment focuses on whether *spatial generalisation* works at
> all, which RF answers cleanly. Adding LSTM would require windowing and
> scaling across four training strategies × 10 downsampling runs, with
> results expected to mirror the RF findings.
