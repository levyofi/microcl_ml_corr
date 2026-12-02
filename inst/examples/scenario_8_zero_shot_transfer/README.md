# Scenario 8: Zero-Shot Spatial Transfer

A correction model is trained exclusively on data from neighbouring sites and applied to
a new location where no logger data exists. Includes a downsampled pooled control to
separate the effect of training data volume from spatial diversity.

**Comparison — Scenario 2 (single logger, Ashkelon 15 m):** RF RMSE = 1.46 °C, 87.8%,
1,528 train rows. Note: the "Specialized (Local Data)" condition here uses all Ashkelon
loggers (3,865 rows), not just one, so it already has ~2.5× more data than Scenario 2.

## Run

```r
# 1. Run the ML pipeline (trains models, evaluates zero-shot transfer, saves results)
source(system.file("examples", "scenario_8_zero_shot_transfer", "run_scenario_8.R", package = "microclCorr"))

# 2. (Optional) Generate diagnostic figures (requires ggplot2, gridExtra, ggpubr, cowplot)
source(system.file("examples", "scenario_8_zero_shot_transfer", "plot_scenario_8.R", package = "microclCorr"))
```

## Input

| File | Description |
|------|-------------|
| `Beach_data_preprocessed.csv` | Pre-aligned logger + NicheMapR data for all beach sites |

The data are split inside the script with `stratified_split_train_val_test()`: whole 7-day
blocks are held out, drawn separately for each beach location (`stratify_col = "location"`), so
all loggers at a location share the same test weeks. Scenarios 4, 5 and 8 use the same call and
seed, so all three are tested on the same rows.

## Sample sizes per strategy (Ashkelon as target example)

| Strategy | Train rows |
|----------|------------|
| Zero-Shot (Nearby Sites) | 6,362 |
| Specialized (Local Data) | 3,865 |
| Pooled (All Sites) | 10,227 |
| Pooled (Downsampled to N) | 3,865 |

## Outputs

| File | Description |
|------|-------------|
| `results/zero_shot_strategies.csv` | RMSE and improvement % per target location and training strategy |
| `zero_shot_transfer.png` | Bar chart comparing the four training strategies at each target location |
| `scenario_8_report.md` | Full results with key findings |

## Key result

Zero-shot transfer achieves 70–75% improvement with no local data at all. The downsampled
pooled control (same N as local, drawn from all three locations) yields 72–86% improvement
vs. 66–88% for local data. Local data is more informative per row at Ashkelon and Range_24
(88% and 82% vs 86% and 78%), but not at Rosh_HaNikra (66% vs 72%).
