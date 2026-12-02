# Scenario 7: Judean Desert — Specialized (Location-Specific) Models

Location-specific models are trained on each of the two desert regions (Mishmar, Tzeelim) and
tested on local sensor sites, aggregated by microhabitat type.

**Comparison baselines:**
- Scenario 3 (single loggers): RF RMSE = 1.926 °C, 74.2% improvement, 262 and 1,757 train rows for its two loggers.
- Scenario 6 (pooled, all 48 loggers): RF avg 2.09 °C, 73.9% improvement, 88,581 train rows.

## 1. Training Sample Sizes per Region

| Region | Train rows | Validation rows | Test rows |
| --- | --- | --- | --- |
| Mishmar | 46,303 | 6,806 | 10,992 |
| Tzeelim | 42,278 | 6,254 | 9,984 |

## 2. Residual Distributions — Before and After Correction

![Desert specialized residual histogram](residual_histogram_desert_specialized.png)

For each of a representative subset of sites, three stacked panels show the distribution of
`measured − predicted` on the held-out test weeks: NicheMapR before correction (red), RF (green)
and LSTM (blue). The NicheMapR distribution
is the same as in Scenario 6 (same test data) — strong positive mean bias (~+7.7 °C) with an
approximately symmetric shape. After correction with the region-specific models, each site's
distribution is centred near zero, with most errors within a few degrees.

## 3. Example Predictions (96 Hours)

![Desert specialized prediction examples](prediction_examples_desert_specialized.png)

## 4. Daily Min / Max Errors (Test Set, averaged across 48 sites)

Two tables, one per error metric. Each cell is **average ± SD across test days**, then averaged
across the 48 sites. RF and LSTM.

**RMSE (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | 7.28 ± 1.28 | 9.13 ± 2.23 |
| RF | 1.25 ± 0.70 | 3.09 ± 1.33 |
| LSTM | 1.16 ± 0.64 | 3.12 ± 1.29 |

**ME (°C) — avg ± SD across days**

| Model | Daily Min | Daily Max |
| --- | --- | --- |
| Baseline | −7.16 ± 1.28 | −8.83 ± 2.23 |
| RF | +0.13 ± 0.94 | −1.03 ± 1.69 |
| LSTM | +0.25 ± 0.90 | −1.34 ± 1.60 |

Nearly identical to the pooled model (Scenario 6: RF daily-min 1.26 °C and daily-max 3.09 °C),
confirming that region-specific training provides negligible improvement over the fully pooled model.

## 5. Per-Region & Microhabitat Summary


| Location | Microhabitat | Model | Avg Base RMSE (°C) | Avg Corrected Test RMSE (°C) | Avg Test Improvement (%) |
| --- | --- | --- | --- | --- | --- |
| **Overall (n=48)** | **All** | **RF** | ** 8.068** | ** 2.090** | **73.9%** |
| **Overall (n=48)** | **All** | **LSTM_2h** | ** 8.068** | ** 2.022** | **74.8%** |
| **Mishmar (n=24)** | **All** | **RF** | ** 8.429** | ** 1.839** | **78.1%** |
| **Mishmar (n=24)** | **All** | **LSTM_2h** | ** 8.429** | ** 1.754** | **79.1%** |
| Mishmar | Bush | RF |  8.579 |  1.831 | 78.7% |
| Mishmar | Bush | LSTM_2h |  8.579 |  1.742 | 79.7% |
| Mishmar | Rock | RF |  8.280 |  1.847 | 77.6% |
| Mishmar | Rock | LSTM_2h |  8.280 |  1.765 | 78.6% |
| **Tzeelim (n=24)** | **All** | **RF** | ** 7.707** | ** 2.342** | **69.7%** |
| **Tzeelim (n=24)** | **All** | **LSTM_2h** | ** 7.707** | ** 2.291** | **70.5%** |
| Tzeelim | Bush | RF |  8.146 |  2.398 | 71.4% |
| Tzeelim | Bush | LSTM_2h |  8.146 |  2.449 | 70.9% |
| Tzeelim | Rock | RF |  7.269 |  2.285 | 67.9% |
| Tzeelim | Rock | LSTM_2h |  7.269 |  2.134 | 70.1% |

## 6. Key Takeaway

Specialized models reduce NicheMapR error by about 74–75% (RF avg 2.090 °C RMSE, 73.9% improvement;
LSTM 2.022 °C, 74.8%), with a larger reduction at Mishmar (RF 78.1%) than at Tzeelim (RF 69.7%).
The single-logger baseline from Scenario 3 (1.926 °C RMSE, 74.2%) is tested on different held-out
weeks and only two loggers, so the two are not directly comparable. Performance is virtually
identical to the pooled model in Scenario 6 (2.090 °C avg RF, 2.023 °C avg LSTM), confirming that region-specific
specialisation adds no measurable benefit over the fully pooled model in the Judean Desert.
