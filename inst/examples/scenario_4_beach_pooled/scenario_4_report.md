# Scenario 4: Beach Habitat — Pooled Spatial Generalization

A single unified model is trained on all 7 beach logger sites combined and evaluated on each
individual site.

**Comparison baseline — Scenario 2 (single logger):** RF RMSE = 1.46 °C, improvement = 87.8%,
trained on 1,528 rows (Ashkelon 15 m only).
The pooled model uses ~7× more training data and is tested on different held-out weeks, so the
two results are not directly comparable (see Scenario 8 for a controlled comparison).

## 1. Training Sample Sizes

| Split | Rows |
| --- | --- |
| Train | 10,227 |
| Validation | 1,403 |
| Test | 2,704 |

The split holds out whole 7-day blocks, drawn separately for each beach location, so all loggers
at a location share the same test weeks (`stratified_split_train_val_test()` with
`stratify_col = "location"`).

## 2. Residual Distributions — Before and After Correction

![Beach pooled residual histogram](residual_histogram_beach_pooled.png)

For each site, three stacked panels show the distribution of `measured − predicted` on the
held-out test weeks: NicheMapR before correction (red), RF (green) and LSTM (blue). The NicheMapR
distribution across all 7 beach loggers is strongly left-skewed (mean ≈ −3.9 °C): NicheMapR
over-predicts coastal surface temperatures, with extreme daytime over-predictions. After RF or
LSTM correction the distribution is centred near zero at every site, with most errors within a
few degrees.

## 3. Example Predictions (96 Hours)

![Beach pooled prediction examples](prediction_examples_beach_pooled.png)

## 4. Daily Min / Max Errors (Test Set, averaged across 7 sites)

Two tables, one per error metric. Each cell is **average ± SD across test days**, then averaged
across the 7 sites.

**RMSE (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | 1.84 ± 1.04 | 17.43 ± 3.89 |
| RF | 1.46 ± 0.71 | 2.52 ± 1.49 |
| LSTM | 1.29 ± 0.63 | 2.21 ± 1.14 |

**ME (°C) — avg ± SD across days** (positive = over-prediction, negative = under-prediction)

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | −1.50 ± 1.07 | +16.91 ± 3.97 |
| RF | +0.54 ± 1.16 | −0.48 ± 2.26 |
| LSTM | +0.47 ± 0.91 | −0.78 ± 1.80 |

Both pooled models strongly reduce the daily-max error (RF 2.52 °C and LSTM 2.21 °C vs 17.43 °C
baseline, an 86–87% reduction) and leave a small mean error. Daily minima are corrected less
(1.46 and 1.29 °C vs 1.84 °C baseline). RF and LSTM perform similarly here.

## 5. Aggregated Hourly Summary


| Model | Avg Base RMSE (°C) | Avg Corrected Test RMSE (°C) | Avg Test Improvement (%) |
| --- | --- | --- | --- |
| RF |  9.636 |  1.998 | 78.5% |
| LSTM_2h |  9.636 |  1.804 | 80.6% |

## 6. Per-Site Results


| Site | Model | Base Test RMSE (°C) | Corrected Test RMSE (°C) | Test Improvement (%) |
| --- | --- | --- | --- | --- |
| Range_24 25 m | RF |  8.641 |  1.958 | 77.3% |
| Range_24 25 m | LSTM_2h |  8.641 |  1.802 | 79.1% |
| Range_24 45 m | RF |  8.533 |  1.846 | 78.4% |
| Range_24 45 m | LSTM_2h |  8.533 |  1.525 | 82.1% |
| Rosh_HaNikra 15 m | RF |  8.926 |  2.543 | 71.5% |
| Rosh_HaNikra 15 m | LSTM_2h |  8.926 |  2.454 | 72.5% |
| Rosh_HaNikra 25 m | RF |  9.111 |  2.170 | 76.2% |
| Rosh_HaNikra 25 m | LSTM_2h |  9.111 |  1.852 | 79.7% |
| Ashkelon 10 m | RF | 12.344 |  1.408 | 88.6% |
| Ashkelon 10 m | LSTM_2h | 12.344 |  1.236 | 90.0% |
| Ashkelon 15 m | RF | 11.194 |  1.655 | 85.2% |
| Ashkelon 15 m | LSTM_2h | 11.194 |  1.548 | 86.2% |
| Rosh_HaNikra 45 m | RF |  8.706 |  2.408 | 72.3% |
| Rosh_HaNikra 45 m | LSTM_2h |  8.706 |  2.209 | 74.6% |

## 7. Key Takeaway

The pooled models reduce NicheMapR error by about 80% on weeks that no logger at the same beach
location was trained on (RF avg 1.998 °C RMSE, 78.5% improvement; LSTM 1.804 °C, 80.6%). The
single-logger baseline from Scenario 2 (1.458 °C RMSE, 87.8%) is tested on different held-out weeks
and a single site, so the two are not directly comparable. The pooled models are slightly more
accurate than the specialized per-location models in Scenario 5 (2.173 °C avg RF, 1.958 °C avg
LSTM), so a single pooled model generalizes at least as well as separate location-specific models.
