# Scenario 8: Zero-Shot Spatial Transfer — Training on Nearby Sites

## Background
In practice, users often want to correct NicheMapR predictions at a **new location where no temperature logger has been deployed**. This scenario evaluates whether a Random Forest model trained on data from neighboring sites can provide meaningful correction at an unseen target site.

**Comparison baseline — Scenario 2 (single logger, Ashkelon 15 m only):** RF RMSE = 1.46 °C,
87.8% improvement, 1,528 train rows. The "Specialized (Local Data)" condition below uses
all Ashkelon loggers combined (3,865 rows), so it already has ~2.5× more data than the
Scenario 2 single-logger baseline.

## 1. Logger Temperature Statistics (Full Dataset)

Daily mean, daily minimum, and daily maximum temperatures averaged across all days (mean ± SD
across days), for all sites within each beach location.

| Location | Daily mean (°C) | Daily min (°C) | Daily max (°C) |
| --- | --- | --- | --- |
| Ashkelon     | 29.92 ± 4.17 | 23.37 ± 2.99 | 39.38 ± 7.39 |
| Range_24     | 32.12 ± 2.02 | 23.04 ± 2.40 | 46.73 ± 3.09 |
| Rosh_HaNikra | 32.66 ± 1.87 | 23.88 ± 3.28 | 45.85 ± 5.37 |

## 2. Residual Distributions — Before and After Correction (Zero-Shot RF)

![Zero-shot residual histogram](residual_histogram_zero_shot.png)

Each column shows one held-out target location. NicheMapR (red, before) is strongly left-skewed
with extreme negative residuals reaching −30 °C — the large daytime over-prediction signal.
The zero-shot RF (green, after) is centred near zero, with a wider spread than the
specialized/pooled models in Scenarios 4–5 at Ashkelon and Range_24, consistent with the higher
zero-shot RMSE there (2.5–3.2 °C vs 1.5–1.9 °C for models that saw local data).

## 3. Example Predictions — Zero-Shot Strategy (96 Hours)

![Zero-shot prediction examples](prediction_examples_zero_shot.png)

## 4. Daily Min / Max Errors — Zero-Shot Strategy (Test Set)

Two tables for strategy A (zero-shot, trained on other 2 locations). Each cell is **average ± SD
across test days**. No LSTM in this scenario (RF only).

**RMSE (°C) — avg ± SD across days**

| Location | Model | Daily Min | Daily Max |
| --- | --- | --- | --- |
| Ashkelon | Baseline | 1.89 ± 1.07 | 22.38 ± 5.76 |
| Ashkelon | RF (zero-shot) | 1.19 ± 0.61 | 5.57 ± 3.17 |
| Range_24 | Baseline | 1.23 ± 0.80 | 14.91 ± 2.18 |
| Range_24 | RF (zero-shot) | 1.96 ± 1.15 | 3.35 ± 1.66 |
| Rosh_HaNikra | Baseline | 2.38 ± 1.73 | 13.54 ± 4.51 |
| Rosh_HaNikra | RF (zero-shot) | 1.54 ± 0.71 | 2.52 ± 1.38 |

**ME (°C) — avg ± SD across days** (positive = over-prediction, negative = under-prediction)

| Location | Model | Daily Min | Daily Max |
| --- | --- | --- | --- |
| Ashkelon | Baseline | −1.57 ± 1.09 | +21.66 ± 5.76 |
| Ashkelon | RF (zero-shot) | +0.18 ± 1.20 | +4.43 ± 3.46 |
| Range_24 | Baseline | −0.90 ± 0.86 | +14.76 ± 2.18 |
| Range_24 | RF (zero-shot) | +1.37 ± 1.44 | −2.27 ± 2.52 |
| Rosh_HaNikra | Baseline | −1.65 ± 1.76 | +12.63 ± 5.00 |
| Rosh_HaNikra | RF (zero-shot) | +0.36 ± 1.53 | −1.85 ± 1.76 |

The zero-shot model substantially reduces daily-max RMSE (Ashkelon: 22.38 → 5.57 °C;
Range_24: 14.91 → 3.35 °C; Rosh_HaNikra: 13.54 → 2.52 °C). At Ashkelon the remaining
daily-max error is well above that of the pooled model in Scenario 4 (2.52 °C averaged across sites).

## 5. Experimental Design
For each Beach location, we:
1. **Zero-Shot (Nearby Sites)**: Train RF on data from the other 2 locations only, excluding all target-site data entirely. This simulates deploying a correction model to a new field site.
2. **Specialized (Local Data)**: Train RF on local data only (upper bound for comparison).
3. **Pooled (All Sites)**: Train on all 3 locations including the target (best case).
4. **Pooled (Downsampled to N)**: Train on a random sample of the pooled data matching the local dataset size. This controls for the effect of training set volume.

## 6. Results
| Target Location | Training Strategy | Train Size | Test Size | Baseline NicheMapR RMSE (°C) | Corrected Test RMSE (°C) | Test Improvement (%) |
| --- | --- | --- | --- | --- | --- | --- |
| **Overall Average (n=3)** | **Zero-Shot (Nearby Sites)** | **6,818** | **901** | **  9.75 ± 1.80** | **  2.65 ± 0.46** | **72.8% ±  2.2%** |
| Ashkelon | Zero-Shot (Nearby Sites) | 6,362 | 687 | 11.815 |  3.152 | 73.3% |
| Range_24 | Zero-Shot (Nearby Sites) | 7,107 | 1,008 |  8.562 |  2.536 | 70.4% |
| Rosh_HaNikra | Zero-Shot (Nearby Sites) | 6,985 | 1,009 |  8.866 |  2.249 | 74.6% |

## 7. Visual Summary — All Strategies
![Zero-Shot Transfer Comparison](zero_shot_transfer.png)

## 8. Key Findings

### Zero-Shot Transfer Provides Substantial Correction
Even without any local training data, the zero-shot model reduces NicheMapR error by **70–75%** across all Beach locations. This confirms that the physical feature representation (radiation, humidity, wind speed, temporal encoding) captures generalizable correction patterns that transfer across sites.

### The Gap to Local Models
At Ashkelon and Range_24, the zero-shot corrected RMSE (3.15 and 2.54°C) is notably higher than that of locally-trained models (1.45 and 1.57°C), indicating that **site-specific physical parameters** (localized albedo, wind blocks, terrain shading) cannot be fully resolved without some local data representation. At Rosh_HaNikra the zero-shot model (2.25°C) did better than both the pooled model (2.45°C) and the local model (3.05°C).

### Practical Recommendation
For a new field site where no logger data is available, deploying a zero-shot correction model trained on nearby regional loggers provides a meaningful first-pass correction (**about 73% error reduction**) over raw NicheMapR output. Once local logger data becomes available, retraining as a specialized or pooled model can improve accuracy further, as it did at two of the three locations here.

