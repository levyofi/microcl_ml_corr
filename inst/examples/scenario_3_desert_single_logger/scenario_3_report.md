# Scenario 3: Judean Desert Habitat (Tzeelim) Report

Local correction models trained on two microhabitats (Rock, Bush) at the Tzeelim desert site.
Only the **Small** object size was used for training and evaluation in this scenario (one Rock
logger and one Bush logger). Medium and Large objects are included in Table 1 for context but
no correction models were trained on them here.
Split: 75% train / 12.5% validation / 12.5% test (random 7-day blocks). Full training set used.

## 1. Training Sample Sizes

| Microhabitat | Train rows | Validation rows | Test rows |
| --- | --- | --- | --- |
| Rock (Rock_S_T_2_W) | 262 | 168 | 168 |
| Bush (Bush_S_T_2_W) | 1,757 | 168 | 168 |


## 2. Logger Temperature Statistics (Full Dataset)

Daily mean, daily minimum, and daily maximum temperatures averaged across all days (mean ± SD
across days).

| Microhabitat | Size   | n hours | Daily mean (°C) | Daily min (°C) | Daily max (°C) |
| ---          | ---    | ---     | ---             | ---            | ---            |
| Rock         | Small  | 598     | 18.66 ± 2.38    | 15.06 ± 1.76   | 23.62 ± 3.80   |
| Rock         | Medium | 2093    | 19.55 ± 2.01    | 17.05 ± 1.88   | 22.03 ± 2.36   |
| Rock         | Large  | 2776    | 18.57 ± 2.32    | 16.74 ± 2.22   | 20.40 ± 2.58   |
| Bush         | Small  | 2093    | 18.90 ± 2.42    | 15.29 ± 2.08   | 24.99 ± 3.58   |
| Bush         | Medium | 2093    | 18.75 ± 2.29    | 15.95 ± 2.10   | 22.64 ± 2.98   |
| Bush         | Large  | 2093    | 18.84 ± 2.21    | 15.20 ± 1.98   | 24.46 ± 3.10   |

All loggers record similar daily means (~19 °C). Larger rock objects show a compressed daily
range (lower max, higher min), reflecting greater thermal mass. Bush daily max is consistently
higher than rock objects of similar size, due to greater radiative exposure above the canopy.
NicheMapR systematically under-predicts by ~7 °C — a consistent cold bias that both models
correct effectively (74% improvement for RF, 73% for LSTM) for the Small size used in training.

## 3. Residual Distributions — Before and After Correction

![Desert residual histograms](residual_histogram_desert.png)

The figure is a grid with one column per logger (Rock, Bush) and one row per model: NicheMapR
before correction (red), RF (green), and LSTM (blue). Each panel shows the distribution of
`measured − predicted` on that logger's held-out test week. Both desert loggers show a strong positive
NicheMapR bias: Rock mean residual ≈ +7.7 °C, Bush ≈ +6.5 °C. Every NicheMapR error is positive:
for Rock the errors form two groups, around +6 and +9.5 °C, and for Bush they have a long tail, up
to about +15 °C. After correction, the distributions are centred within about 1 °C of zero (Rock:
+1.2 °C for RF and +1.1 °C for LSTM; Bush: +0.6 °C for both), confirming the bias is mostly a
consistent, learnable offset that both models remove.

## 4. Example Predictions (96 Hours)

![Desert predictions example](prediction_examples_desert.png)

The panels show the first 96 hours of each logger's held-out test week (Rock: Feb 12–18;
Bush: Feb 19–25).

## 5. Daily Min / Max Errors (Test Set)

Two tables, one per error metric. Each cell is **average ± SD across test days**.
Models were trained and evaluated on **Small** objects only.

**RMSE (°C) — avg ± SD across days**

| Microhabitat | Size | Model | Daily Min | Daily Max |
| --- | --- | --- | --- | --- |
| Bush | Small | Baseline | 4.17 ± 1.01 | 11.64 ± 3.87 |
| Bush | Small | RF | 0.70 ± 0.45 | 4.10 ± 1.26 |
| Bush | Small | LSTM | 1.13 ± 0.48 | 4.75 ± 1.84 |
| Rock | Small | Baseline | 5.90 ± 1.51 | 10.70 ± 0.98 |
| Rock | Small | RF | 1.45 ± 1.12 | 1.68 ± 0.79 |
| Rock | Small | LSTM | 1.62 ± 1.14 | 1.75 ± 0.84 |

**ME (°C) — avg ± SD across days** (positive = over-prediction, negative = under-prediction)

| Microhabitat | Size | Model | Daily Min | Daily Max |
| --- | --- | --- | --- | --- |
| Bush | Small | Baseline | −4.07 ± 1.01 | −11.08 ± 3.87 |
| Bush | Small | RF | +0.36 ± 0.65 | −2.38 ± 3.60 |
| Bush | Small | LSTM | −0.02 ± 1.22 | −2.76 ± 4.18 |
| Rock | Small | Baseline | −5.73 ± 1.51 | −10.66 ± 0.98 |
| Rock | Small | RF | −0.99 ± 1.14 | −1.46 ± 0.90 |
| Rock | Small | LSTM | −1.23 ± 1.14 | −1.57 ± 0.84 |

The baseline ME is strongly negative for both microhabitats (about −4 to −6 °C for daily minima
and −11 °C for daily maxima), confirming NicheMapR's consistent cold bias. Both models remove most
of it. A cold bias remains for daily maxima (ME between −1.46 and −2.76 °C) and, for Rock, for
daily minima (about −1 °C). RF has a slightly lower RMSE than LSTM for daily minima and maxima in
both microhabitats. Both models reduce daily extremes RMSE by roughly 60–85%.

## 6. Performance on Held-Out Test Data (Full Training Set)


| Microhabitat | Baseline NicheMapR RMSE (°C) | RF Test RMSE (°C) | RF Imp (%) | LSTM (2h) Test RMSE (°C) | LSTM (2h) Imp (%) |
| --- | --- | --- | --- | --- | --- |
| Rock  |  7.941 |  1.532 | 80.7% |  1.458 | 81.6% |
| Bush  |  7.162 |  2.321 | 67.6% |  2.580 | 64.0% |
| **Average** | ** 7.551** | ** 1.926** | **74.2%** | ** 2.019** | **72.8%** |

## 7. Key Takeaway

RF and LSTM perform similarly on average (74.2% vs. 72.8% improvement): LSTM is slightly better
on Rock (1.46 vs. 1.53 °C RMSE) and RF is better on Bush (2.32 vs. 2.58 °C). The NicheMapR
baseline error is large (~7.6 °C) due to the complex rock and bush surface energy balance; both
models correct it substantially.
To find the minimum number of training days needed, use `find_min_training_days()` in `examples_utility_functions.R`.

---

> **Note on reproducibility:** Results use seed 42 for the split (`SPLIT_SEED` in
> `examples_utility_functions.R`) and for model training, as in every other scenario. This split
> assigns Feb 12–18 (Rock) and Feb 19–25 (Bush) as the test blocks. All random seeds are fixed, so
> re-running the scripts on the same setup reproduces these numbers exactly; on a different
> machine or TensorFlow version the LSTM numbers may differ slightly. A different split seed holds
> out different weeks, and the numbers then change.
