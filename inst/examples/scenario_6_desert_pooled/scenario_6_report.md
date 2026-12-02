# Scenario 6: Judean Desert — Pooled Spatial Generalization

A single unified model trained on all 48 Judean Desert loggers is evaluated per site and aggregated
by Region (Mishmar vs Tzeelim) and Microhabitat (Bush vs Rock).

**Comparison baseline — Scenario 3 (single loggers):** RF RMSE = 1.926 °C overall, 74.2%
improvement, trained on 262 rows (Rock_S_T_2_W) and 1,757 rows (Bush_S_T_2_W) respectively.
The pooled model uses 88,581 training rows — far more data — and is tested on different held-out
weeks, so the two results are not directly comparable.

## 1. Training Sample Sizes

| Split | Rows |
| --- | --- |
| Train | 88,581 |
| Validation | 13,060 |
| Test | 20,976 |

The split holds out whole 7-day blocks, drawn separately for each deployment season, so all 48
loggers share the same test weeks (`stratified_split_train_val_test()` with
`stratify_col = "Season"`).

## 2. Residual Distributions — Before and After Correction

![Desert pooled residual histogram](residual_histogram_desert_pooled.png)

For each of a representative subset of sites, three stacked panels show the distribution of
`measured − predicted` on the held-out test weeks: NicheMapR before correction (red), RF (green)
and LSTM (blue). The NicheMapR distribution
shows a strong positive mean bias (~+7.7 °C): NicheMapR systematically under-predicts desert
surface temperatures with an approximately symmetric shape — a consistent cold bias. After
correction, the distribution at each site is centred near zero, with most errors within a few
degrees.

## 3. Example Predictions (96 Hours)

![Desert pooled prediction examples](prediction_examples_desert_pooled.png)

## 4. Daily Min / Max Errors (Test Set, averaged across 48 sites)

Two tables, one per error metric. Each cell is **average ± SD across test days**, then averaged
across the 48 sites. RF and LSTM.

**RMSE (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | 7.28 ± 1.28 | 9.13 ± 2.23 |
| RF | 1.26 ± 0.69 | 3.09 ± 1.33 |
| LSTM | 1.11 ± 0.62 | 3.01 ± 1.24 |

**ME (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | −7.16 ± 1.28 | −8.83 ± 2.23 |
| RF | +0.14 ± 0.95 | −1.14 ± 1.66 |
| LSTM | +0.12 ± 0.89 | −1.01 ± 1.57 |

Both pooled models correct daily minima well (RF 1.26 °C and LSTM 1.11 °C vs 7.28 °C baseline). Daily
maxima are harder to capture (RF 3.09 °C and LSTM 3.01 °C vs 9.13 °C baseline). Baseline ME is
negative (cold bias).

## 5. Aggregated Summary


| Region | Microhabitat | Model | Avg Base RMSE (°C) | Avg Corrected Test RMSE (°C) | Avg Test Improvement (%) |
| --- | --- | --- | --- | --- | --- |
| **Overall (n=48)** | **All** | **RF** | ** 8.068** | ** 2.090** | **73.9%** |
| **Overall (n=48)** | **All** | **LSTM_2h** | ** 8.068** | ** 2.023** | **74.6%** |
| **Mishmar (n=24)** | **All** | **RF** | ** 8.429** | ** 1.809** | **78.4%** |
| **Mishmar (n=24)** | **All** | **LSTM_2h** | ** 8.429** | ** 1.770** | **78.9%** |
| Mishmar | Bush | RF |  8.579 |  1.785 | 79.2% |
| Mishmar | Bush | LSTM_2h |  8.579 |  1.685 | 80.4% |
| Mishmar | Rock | RF |  8.280 |  1.834 | 77.7% |
| Mishmar | Rock | LSTM_2h |  8.280 |  1.854 | 77.4% |
| **Tzeelim (n=24)** | **All** | **RF** | ** 7.707** | ** 2.371** | **69.4%** |
| **Tzeelim (n=24)** | **All** | **LSTM_2h** | ** 7.707** | ** 2.276** | **70.4%** |
| Tzeelim | Bush | RF |  8.146 |  2.489 | 70.5% |
| Tzeelim | Bush | LSTM_2h |  8.146 |  2.255 | 73.1% |
| Tzeelim | Rock | RF |  7.269 |  2.252 | 68.3% |
| Tzeelim | Rock | LSTM_2h |  7.269 |  2.297 | 67.6% |

## 6. Key Takeaway

The pooled models reduce NicheMapR error by about 74–75% on weeks that no desert logger was trained
on (RF avg 2.090 °C RMSE, 73.9% improvement; LSTM 2.023 °C, 74.6%). The single-logger baseline
from Scenario 3 (1.926 °C RMSE, 74.2%) is tested on different held-out weeks and only two loggers,
so the two are not directly comparable. Performance is virtually identical to the specialized
per-region models in Scenario 7 (2.090 °C avg RF, 2.022 °C avg LSTM), confirming that pooling all
48 desert loggers into one model does not hurt accuracy relative to region-specific models.
Daily-max RMSE (RF 3.09 °C) is larger than daily-min RMSE (RF 1.26 °C), indicating that extreme daytime peaks remain
harder to capture across a spatially heterogeneous 48-logger pool.
