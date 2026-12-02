# Scenario 1: Mediterranean Valley Habitat (Harod) Report

Local correction models trained on three microhabitats (Sun, Shade, Air) at the Harod valley site.
Split: 75% train / 12.5% validation / 12.5% test (random 7-day blocks). Full training set used.

## 1. Training Sample Sizes

| Microhabitat | Train rows | Validation rows | Test rows |
| --- | --- | --- | --- |
| Sun | 985 | 168 | 168 |
| Shade | 985 | 168 | 168 |
| Air | 984 | 168 | 168 |

Test block: **May 14–20** (`SPLIT_SEED = 42`). Section 7 repeats the analysis with each of the
eight weeks held out in turn: the errors for this week are close to the eight-week average, whereas
Apr 2–8, the week held out by the seed used earlier (123), gives the weakest results, with
over-correction for all three loggers.

## 2. Logger Temperature Statistics (Full Dataset)

Daily mean, daily minimum, and daily maximum temperatures averaged across all days (mean ± SD
across days). These summarise the typical diurnal range each logger experienced.

| Microhabitat | Daily mean (°C) | Daily min (°C) | Daily max (°C) |
| --- | --- | --- | --- |
| Sun   | 31.99 ± 4.19 | 18.38 ± 3.08 | 53.91 ± 8.21 |
| Shade | 24.35 ± 3.34 | 19.23 ± 2.92 | 34.16 ± 6.02 |
| Air   | 23.30 ± 3.67 | 15.38 ± 3.26 | 32.08 ± 5.14 |

Sun has the widest daily range and highest day-to-day variability (daily max SD ≈ 8 °C) due to
direct insolation. Air has the narrowest range, consistent with NicheMapR's stronger baseline
performance there.

## 3. Residual Distributions — Before and After Correction

![Valley residual histograms](residual_histogram_valley.png)

The figure is a grid with one column per logger (Air, Sun, Shade) and one row per model:
NicheMapR before correction (red), RF (green), and LSTM (blue). Each panel shows the distribution
of `measured − predicted` on the held-out test week. A distribution centred at zero with narrow
spread means the model has no bias and small errors. Before correction, NicheMapR under-predicts
on average by 6.0 °C in Sun, 9.6 °C in Shade, and 1.2 °C in Air, and the errors are widely
spread, especially in Sun. After correction the distributions are much narrower and close to zero
for Air (mean error +0.2 °C for RF, +0.3 °C for LSTM) and Sun (+1.2 °C and +0.9 °C). In Shade
both models still under-predict slightly (+1.3 °C and +1.2 °C).

## 4. Example Predictions (96 Hours)

![Valley predictions example](prediction_examples_valley.png)

The panels show the first 96 hours of the held-out test week (May 14–18).

## 5. Daily Min / Max Errors (Test Set)

Two tables, one per error metric. Each cell is **average ± SD across test days**.
RMSE measures magnitude; ME (signed) reveals directional bias — positive = model over-predicts,
negative = model under-predicts.

**RMSE (°C) — avg ± SD across days**

| Microhabitat | Model | Daily Min | Daily Max |
| --- | --- | --- | --- |
| Air | Baseline | 0.71 ± 0.19 | 3.43 ± 1.10 |
| Air | RF | 0.60 ± 0.40 | 1.72 ± 1.37 |
| Air | LSTM | 0.54 ± 0.30 | 1.80 ± 1.39 |
| Shade | Baseline | 6.25 ± 1.09 | 19.35 ± 3.34 |
| Shade | RF | 1.08 ± 0.55 | 4.42 ± 2.17 |
| Shade | LSTM | 0.82 ± 0.45 | 5.05 ± 2.07 |
| Sun | Baseline | 4.58 ± 1.97 | 14.59 ± 7.84 |
| Sun | RF | 1.56 ± 0.81 | 1.97 ± 1.39 |
| Sun | LSTM | 1.47 ± 0.88 | 2.54 ± 1.57 |

**ME (°C) — avg ± SD across days** (positive = model over-predicts, negative = under-predicts)

| Microhabitat | Model | Daily Min | Daily Max |
| --- | --- | --- | --- |
| Air | Baseline | −0.28 ± 0.70 | −3.27 ± 1.10 |
| Air | RF | −0.14 ± 0.63 | −1.14 ± 1.39 |
| Air | LSTM | +0.15 ± 0.56 | −1.21 ± 1.44 |
| Shade | Baseline | −6.17 ± 1.09 | −19.10 ± 3.34 |
| Shade | RF | −0.96 ± 0.55 | −3.42 ± 3.02 |
| Shade | LSTM | −0.56 ± 0.64 | −4.68 ± 2.07 |
| Sun | Baseline | −4.20 ± 1.97 | −5.11 ± 14.76 |
| Sun | RF | +0.51 ± 1.59 | −0.81 ± 1.94 |
| Sun | LSTM | +0.38 ± 1.54 | −1.24 ± 2.39 |

The baseline ME is negative for all three microhabitats (NicheMapR under-predicts), most
strongly in Shade (daily max ME −19.10 °C). Both models remove most of this bias: after
correction the daily min ME is within ±1 °C for Sun, Shade, and Air. The daily max ME is small
for Air and Sun (−0.8 to −1.2 °C) but remains larger in Shade (RF −3.42 °C, LSTM −4.68 °C),
where both models still under-predict the hottest hours. The large baseline daily-max SD for
Sun (±14.76 °C) reflects NicheMapR's highly variable performance on extreme daytime peaks.

## 6. Performance on Held-Out Test Data (Full Training Set)


| Microhabitat | Baseline NicheMapR RMSE (°C) | RF Test RMSE (°C) | RF Imp (%) | LSTM (2h) Test RMSE (°C) | LSTM (2h) Imp (%) |
| --- | --- | --- | --- | --- | --- |
| Sun   |  9.140 |  3.855 | 57.8% |  3.490 | 61.8% |
| Shade | 10.538 |  2.055 | 80.5% |  1.874 | 82.2% |
| Air   |  2.076 |  1.177 | 43.3% |  1.245 | 40.0% |
| **Average** | ** 7.251** | ** 2.362** | **60.5%** | ** 2.203** | **61.3%** |

## 7. Sensitivity to Test Block Selection

The record spans eight weeks, and the main results (Sections 3–6) hold out one of them
(May 14–20). To show how much the results depend on that choice, the example was run eight
times, each time with a split seed that holds out a different week, so that every week is the
test week once. Each run trains new RF and LSTM models on the remaining weeks, exactly as
`run_scenario_1.R` does. The row in bold is the main run, the one reported in Sections 3 to 6.

To reproduce a row, set `SPLIT_SEED` in `examples_utility_functions.R` to the seed listed and
run `run_scenario_1.R` followed by `scenario_1_stats.R`.

All values are in °C. Mean error is `measured − predicted`, averaged over the test week: a
positive value means the prediction is too cold, a negative value that it is too warm (for a
corrected prediction, over-correction). This is the sign used in the histograms of Section 3;
the ME tables in Section 5 use the opposite sign. The last week (May 21–27) has six days of data.

| Test week (split seed) | NicheMapR RMSE | RF RMSE | LSTM RMSE | NicheMapR mean error, test week | NicheMapR mean error, training weeks | RF mean error | LSTM mean error |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Sun** | | | | | | | |
| Apr 2–8 (123) | 8.17 | 3.53 | 3.46 | +6.31 | +4.93 | −1.89 | −1.95 |
| Apr 9–15 (9) | 9.91 | 3.16 | 4.06 | +8.08 | +5.10 | −1.19 | −0.92 |
| Apr 16–22 (2) | 8.68 | 3.02 | 3.57 | +5.97 | +5.16 | +0.02 | +0.82 |
| Apr 23–29 (11) | 8.95 | 4.26 | 3.32 | +4.55 | +5.76 | −0.35 | +0.26 |
| Apr 30–May 6 (1) | 12.04 | 4.40 | 4.19 | +9.05 | +4.99 | +1.70 | +1.39 |
| May 7–13 (34) | 7.52 | 4.02 | 2.90 | +3.34 | +5.97 | +0.42 | −0.40 |
| **May 14–20 (42)** | **9.14** | **3.86** | **3.49** | **+6.00** | **+5.52** | **+1.17** | **+0.88** |
| May 21–27 (3) | 5.64 | 2.98 | 3.53 | +1.12 | +6.16 | −1.63 | −1.69 |
| **Shade** | | | | | | | |
| Apr 2–8 (123) | 5.53 | 2.85 | 2.72 | +4.96 | +8.22 | −2.49 | −2.33 |
| Apr 9–15 (9) | 6.35 | 1.80 | 2.13 | +5.84 | +8.59 | −1.26 | −0.88 |
| Apr 16–22 (2) | 9.07 | 1.11 | 1.16 | +8.21 | +8.04 | +0.14 | +0.05 |
| Apr 23–29 (11) | 7.79 | 1.60 | 1.32 | +7.12 | +7.82 | −0.15 | +0.07 |
| Apr 30–May 6 (1) | 8.67 | 1.70 | 1.81 | +7.99 | +7.43 | +0.79 | +0.72 |
| May 7–13 (34) | 10.62 | 1.33 | 1.25 | +9.74 | +7.37 | +0.59 | +0.61 |
| **May 14–20 (42)** | **10.54** | **2.06** | **1.87** | **+9.61** | **+7.39** | **+1.30** | **+1.24** |
| May 21–27 (3) | 10.08 | 1.56 | 2.80 | +9.02 | +8.07 | −0.18 | −0.13 |
| **Air** | | | | | | | |
| Apr 2–8 (123) | 1.79 | 1.47 | 1.47 | +0.13 | +1.05 | −0.85 | −1.02 |
| Apr 9–15 (9) | 1.76 | 1.37 | 1.28 | +0.42 | +1.17 | −0.68 | −0.27 |
| Apr 16–22 (2) | 2.40 | 1.46 | 1.60 | +0.83 | +1.05 | +0.21 | +0.45 |
| Apr 23–29 (11) | 2.04 | 1.06 | 1.09 | +1.16 | +0.93 | −0.04 | −0.10 |
| Apr 30–May 6 (1) | 2.02 | 1.11 | 1.24 | +1.09 | +0.86 | +0.28 | +0.39 |
| May 7–13 (34) | 2.31 | 1.37 | 1.36 | +1.30 | +0.90 | +0.51 | +0.64 |
| **May 14–20 (42)** | **2.08** | **1.18** | **1.25** | **+1.25** | **+0.91** | **+0.18** | **+0.27** |
| May 21–27 (3) | 2.38 | 1.20 | 1.30 | +1.47 | +1.00 | +0.01 | −0.09 |

Average of the three loggers:

| Test week (split seed) | NicheMapR RMSE | RF RMSE | RF improvement | LSTM RMSE | LSTM improvement |
| --- | --- | --- | --- | --- | --- |
| Apr 2–8 (123) | 5.16 | 2.62 | 41.0% | 2.55 | 42.1% |
| Apr 9–15 (9) | 6.01 | 2.11 | 54.1% | 2.49 | 50.8% |
| Apr 16–22 (2) | 6.72 | 1.86 | 64.1% | 2.11 | 59.9% |
| Apr 23–29 (11) | 6.26 | 2.31 | 60.0% | 1.91 | 64.1% |
| Apr 30–May 6 (1) | 7.58 | 2.40 | 63.0% | 2.41 | 61.0% |
| May 7–13 (34) | 6.82 | 2.24 | 58.3% | 1.84 | 63.6% |
| **May 14–20 (42)** | **7.25** | **2.36** | **60.5%** | **2.20** | **61.3%** |
| May 21–27 (3) | 6.03 | 1.92 | 60.4% | 2.54 | 51.7% |
| Mean of the eight weeks | 6.48 | 2.23 | 57.7% | 2.26 | 56.8% |

**Key findings:**

- **The week used for the main results is typical.** Its average RMSE (RF 2.36 °C, LSTM
  2.20 °C) is close to the mean of the eight weeks (2.23 and 2.26 °C). Its improvement (60.5%
  and 61.3%) is a few points above the eight-week mean (57.7% and 56.8%).
- **The results do depend on the week.** Averaged over the three loggers, the corrected RMSE
  ranges from 1.86 to 2.62 °C for RF and from 1.84 to 2.55 °C for LSTM, and the improvement from
  41% to 64%.
- **Neither model is consistently better.** LSTM has the lower RMSE in 12 of the 24
  logger-by-week combinations.
- **There is no systematic over- or under-correction.** Averaged over the eight weeks, the mean
  error after correction is within 0.25 °C of zero for every logger and both models; in any
  single week it lies between −2.5 and +1.7 °C.
- **The sign of the remaining error follows the difference in NicheMapR bias between the test
  week and the training weeks.** In Shade, for example, the bias of Apr 2–8 (+4.96 °C) is much
  smaller than that of its training weeks (+8.22 °C), and both models over-correct (mean error
  −2.49 and −2.33 °C). The bias of May 14–20 (+9.61 °C) is larger than that of its training weeks
  (+7.39 °C), and both models under-correct (+1.30 and +1.24 °C). Across the eight weeks this
  relation is strong for Shade and Air (correlation 0.7 to 0.9) and weak for Sun (0.3 to 0.4).
- **Apr 2–8 gives the weakest results** (41–42% improvement), with over-correction for all three
  loggers. This is the week held out by a split seed of 123, which an earlier version of this
  example used.
- A single 7-day test block from an 8-week record therefore gives an estimate that depends on
  the week. The mean of the eight weeks above is a more stable summary.

## 8. Key Takeaway

On the held-out week (May 14–20) both models reduce the NicheMapR error substantially: RF by
60.5% on average (7.25 → 2.36 °C RMSE) and LSTM by 61.3% (2.20 °C). The reduction is largest in
Shade (RF 80.5%, LSTM 82.2%), driven by NicheMapR's very large cold bias on that test week
(baseline RMSE 10.5 °C), intermediate in Sun (57.8% and 61.8%), and smallest in Air (43.3% and
40.0%), where the baseline error is already small (2.1 °C). The two models perform similarly:
LSTM is slightly better in Sun and Shade, RF in Air. Section 7 shows how the results change
when a different week is held out: the errors for May 14–20 are close to the average of the eight
possible test weeks, and the over-correction seen with the original seed (Apr 2–8 test block)
reflects that week rather than a systematic model flaw.
To find the minimum number of training days needed, use `find_min_training_days()` in `examples_utility_functions.R`.

---

> **Note on reproducibility:** Results use split seed 42 (`SPLIT_SEED`), which assigns May 14–20
> as the test block. Section 7 gives the results for every possible test week; the errors for
> May 14–20 are close to the eight-week average. All random seeds are fixed, so re-running the
> scripts on the same setup reproduces these numbers exactly; on a different machine or
> TensorFlow version the LSTM numbers may differ slightly.
