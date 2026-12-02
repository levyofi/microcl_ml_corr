# Scenario 5: Beach Habitat — Specialized (Location-Specific) Models

Location-specific models are trained on each of the three coastal locations (Ashkelon, Range_24,
Rosh_HaNikra) and tested on local sensor sites.

**Comparison baselines:**
- Scenario 2 (single logger, Ashkelon 15 m only): RF RMSE = 1.46 °C, 87.8% improvement, 1,528 train rows.
- Scenario 4 (pooled, all 7 loggers): RF avg RMSE = 2.00 °C, 78.5% improvement, 10,227 train rows.

## 1. Training Sample Sizes per Location

| Location | Train rows | Validation rows | Test rows |
| --- | --- | --- | --- |
| Ashkelon | 3,865 | 415 | 687 |
| Range_24 | 3,120 | 336 | 1,008 |
| Rosh_HaNikra | 3,242 | 652 | 1,009 |

## 2. Residual Distributions — Before and After Correction

![Beach specialized residual histogram](residual_histogram_beach_specialized.png)

For each site, three stacked panels show the distribution of `measured − predicted` on the
held-out test weeks: NicheMapR before correction (red), RF (green) and LSTM (blue). The NicheMapR
distribution is identical to Scenario 4 (same test data) — strongly left-skewed, mean ≈ −3.9 °C.
After correction with the location-specific models, the distribution at each site is centred
near zero, with most errors within a few degrees.

## 3. Example Predictions (96 Hours)

![Beach specialized prediction examples](prediction_examples_beach_specialized.png)

## 4. Daily Min / Max Errors (Test Set, averaged across 7 sites)

Two tables, one per error metric. Each cell is **average ± SD across test days**, then averaged
across the 7 sites. RF and LSTM.

**RMSE (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | 1.84 ± 1.04 | 17.43 ± 3.89 |
| RF | 1.47 ± 0.82 | 2.86 ± 1.71 |
| LSTM | 1.38 ± 0.75 | 2.32 ± 1.37 |

**ME (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | −1.50 ± 1.07 | +16.91 ± 3.97 |
| RF | +0.48 ± 1.28 | −0.76 ± 2.54 |
| LSTM | −0.01 ± 1.04 | −0.78 ± 2.05 |

Daily extremes are corrected slightly less well than by the pooled model in Scenario 4
(daily-max RMSE: RF 2.86 vs 2.52 °C, LSTM 2.32 vs 2.21 °C; daily-min RMSE: RF 1.47 vs 1.46 °C,
LSTM 1.38 vs 1.29 °C).

## 5. Per-Location Summary


| Location | Model | Avg Base RMSE (°C) | Avg Corrected Test RMSE (°C) | Avg Test Improvement (%) |
| --- | --- | --- | --- | --- |
| Ashkelon | RF | 11.769 |  1.448 | 87.7% |
| Ashkelon | LSTM_2h | 11.769 |  1.469 | 87.4% |
| Range_24 | RF |  8.587 |  1.573 | 81.7% |
| Range_24 | LSTM_2h |  8.587 |  1.264 | 85.3% |
| Rosh_HaNikra | RF |  8.914 |  3.055 | 65.7% |
| Rosh_HaNikra | LSTM_2h |  8.914 |  2.747 | 69.1% |

## 6. Key Takeaway

Specialized models reduce NicheMapR error by about 77–79% (RF avg 2.173 °C RMSE, 76.6%
improvement; LSTM 1.958 °C, 79.0%). The single-logger baseline from Scenario 2 (1.458 °C RMSE,
87.8%) is tested on different held-out weeks and a single site, so the two are not directly
comparable. The pooled model in Scenario 4 is slightly more accurate (RF 1.998 °C, LSTM 1.804 °C):
location-specific models come within about 0.2 °C of the full pooled model while using only about
a third of the data (3,120–3,865 rows per location). Results differ by location: about 82–88%
improvement at Ashkelon and Range_24, and 66–69% at Rosh_HaNikra.
