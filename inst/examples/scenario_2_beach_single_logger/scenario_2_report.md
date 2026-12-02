# Scenario 2: Coastal Beach Habitat (Ashkelon 15 m) Report

Local correction model trained on a single beach logger (Ashkelon 15 m).
Split: 75% train / 12.5% validation / 12.5% test (random 7-day blocks). Full training set used.

## 1. Training Sample Sizes

| Location | Train rows | Validation rows | Test rows |
| --- | --- | --- | --- |
| Ashkelon 15 m | 1,528 | 168 | 168 |


## 2. Logger Temperature Statistics (Full Dataset)

Daily mean, daily minimum, and daily maximum temperatures averaged across all days (mean ± SD
across days).

| Logger | Daily mean (°C) | Daily min (°C) | Daily max (°C) |
| --- | --- | --- | --- |
| Ashkelon 15 m | 33.44 ± 1.02 | 25.07 ± 1.56 | 46.16 ± 1.81 |

The logger records a warm, narrow summer range typical of a sun-exposed coastal sand surface.
NicheMapR greatly exaggerates daytime maxima, driving the large baseline RMSE.

## 3. Residual Distributions — Before and After Correction

![Beach residual histogram](residual_histogram_beach.png)

The figure has one panel per model: NicheMapR before correction (red), RF (green), and LSTM
(blue). Each panel shows the distribution of `measured − predicted` on the held-out test week.
Before correction the distribution has a long negative tail (mean −6.0 °C, with values down to
−30 °C): NicheMapR over-predicts the daytime sand surface temperature by as much as 30 °C,
while its night-time errors are small. After correction both distributions are narrow and centred
close to zero (mean error −0.3 °C for both RF and LSTM), and all errors are within ±5 °C.

## 4. Example Predictions (96 Hours)

![Beach predictions example](prediction_examples_beach.png)

The panel shows the first 96 hours (four days, starting Jul 21) of the held-out test week
(Jul 21–27).

## 5. Daily Min / Max Errors (Test Set)

Two tables, one per error metric. Each cell is **average ± SD across test days**.

**RMSE (°C) — avg ± SD across days**

| Logger | Model | Daily Min | Daily Max |
| --- | --- | --- | --- |
| Ashkelon 15 m | Baseline | 1.57 ± 0.60 | 20.84 ± 1.73 |
| Ashkelon 15 m | RF | 0.49 ± 0.19 | 1.33 ± 0.66 |
| Ashkelon 15 m | LSTM | 0.46 ± 0.33 | 1.23 ± 0.73 |

**ME (°C) — avg ± SD across days** (positive = over-prediction, negative = under-prediction)

| Logger | Model | Daily Min | Daily Max |
| --- | --- | --- | --- |
| Ashkelon 15 m | Baseline | −1.46 ± 0.60 | +20.78 ± 1.73 |
| Ashkelon 15 m | RF | +0.06 ± 0.52 | −0.83 ± 1.13 |
| Ashkelon 15 m | LSTM | −0.06 ± 0.49 | −0.72 ± 1.07 |

The baseline daily-max RMSE (20.84 °C) far exceeds the hourly RMSE (~12 °C), and the large positive
ME shows that NicheMapR strongly over-predicts daytime peaks. Both models reduce the daily-max RMSE
by more than 93%, to 1.33 °C (RF) and 1.23 °C (LSTM), and both slightly under-predict the daily
maximum (ME −0.83 °C for RF, −0.72 °C for LSTM). Daily minima are predicted about equally well
(RMSE 0.49 °C for RF, 0.46 °C for LSTM).

## 6. Performance on Held-Out Test Data (Full Training Set)


| Model | Baseline NicheMapR RMSE (°C) | Corrected Test RMSE (°C) | Test Improvement (%) |
| --- | --- | --- | --- |
| RF | 11.946 |  1.458 | 87.8% |
| LSTM_2h | 11.946 |  1.130 | 90.5% |

## 7. Key Takeaway

Both RF and LSTM achieve large, similar improvements over the NicheMapR baseline (87.8% for RF,
90.5% for LSTM), demonstrating that even a single beach logger provides sufficient signal to
substantially reduce coastal microclimate errors. The very high baseline error reflects NicheMapR's
difficulty with the complex coastal energy balance; after correction, both models reach sub-1.5 °C
RMSE (1.46 °C for RF, 1.13 °C for LSTM).
To find the minimum number of training days needed, use `find_min_training_days()` in `examples_utility_functions.R`.

---

> **Note on reproducibility:** Results use seed 42 for the split (`SPLIT_SEED` in
> `examples_utility_functions.R`) and for model training, as in every other scenario. This split
> assigns Jul 21–27 as the test block. All random seeds are fixed, so re-running the scripts on
> the same setup reproduces these numbers exactly; on a different machine or TensorFlow version
> the LSTM numbers may differ slightly. A different split seed can hold out a different week, and
> the numbers then change.
