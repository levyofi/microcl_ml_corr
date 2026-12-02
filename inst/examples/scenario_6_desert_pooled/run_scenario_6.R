# =============================================================================
# Scenario 6: Judean Desert — Pooled Spatial Generalization
# =============================================================================
# Goal: Train ONE shared model on data from all 48 desert loggers combined,
#       then test how well it corrects predictions at each individual site.
#       Results are aggregated by region (Mishmar / Tzeelim) and microhabitat
#       type (Bush / Rock).
#
# Compare with: Scenario 3 (single logger), Scenario 7 (per-region models)
# Note: the pooled model uses far more training data than Scenario 3, so
#       the performance difference is not purely due to spatial diversity.
#
# Prerequisites:
#   This scenario trains and evaluates an LSTM neural network alongside
#   Random Forest. Running LSTM models requires Python with TensorFlow and Keras.
#   It is not good practice to install software packages automatically without
#   explicit user instruction. Before running this scenario for the first time,
#   please configure and install the required environment by running:
#       library(microclCorr)
#       setup_tensorflow()
#
# Note:
#   This script trains the models, evaluates performance, and outputs CSV results.
#   To generate diagnostic figures, run plot_scenario_6.R (requires ggplot2,
#   gridExtra, ggpubr, and cowplot).
# =============================================================================

helpers_candidates <- c(
  "examples_utility_functions.R",
  file.path("..", "examples_utility_functions.R"),
  file.path("inst", "examples", "examples_utility_functions.R"),
  file.path("..", "inst", "examples", "examples_utility_functions.R"),
  file.path("..", "..", "inst", "examples", "examples_utility_functions.R"),
  system.file("examples", "examples_utility_functions.R", package = "microclCorr")
)
helpers_file <- helpers_candidates[nzchar(helpers_candidates) & file.exists(helpers_candidates)][1]
if (is.na(helpers_file) || !file.exists(helpers_file)) {
  stop("Could not locate examples_utility_functions.R. Please run from the repository or ensure package examples are available.", call. = FALSE)
}
source(helpers_file)
check_lstm_environment()
library(microclCorr)

# ── Settings ──────────────────────────────────────────────────────────────────
SEED        <- 42
SITE_COL    <- "site_id"

DATA_PATH   <- get_example_data("desert_data_preprocessed.csv")
RESULTS_DIR <- file.path("inst", "examples", "scenario_6_desert_pooled", "results")
dir.create(RESULTS_DIR, showWarnings = FALSE, recursive = TRUE)

cat("=== Scenario 6: Desert Pooled ===\n")

# ── Step 1: Load data ─────────────────────────────────────────────────────────
# All 48 desert loggers are stored in one pre-aligned CSV file.
data <- load_prepared_csv_data(DATA_PATH,
                               datetime_format = "%Y-%m-%d %H:%M:%S",
                               includes_index  = TRUE)

# ── Step 2: Split into train / validation / test ───────────────────────────────
# Rows are divided into 7-day blocks, which are randomly assigned to training
# (75%), validation (12.5%) and test (12.5%). The blocks are drawn separately
# for each deployment season (stratify_col = "Season"), so all loggers
# recording in a season, at both locations, share the same held-out weeks:
# during a test week, no logger is in the training set. Scenario 7 uses the
# same call and the same SPLIT_SEED, so both scenarios are evaluated on the
# same test rows for a fair comparison.
splits <- stratified_split_train_val_test(data,
                                          train_pct    = 0.75,
                                          val_pct      = 0.125,
                                          stratify_col = "Season",
                                          block_days   = 7,
                                          seed         = SPLIT_SEED)
cat(sprintf("Train: %d | Validation: %d | Test: %d rows\n",
            nrow(splits$train), nrow(splits$val), nrow(splits$test)))

# ── Step 3: Select predictor columns ──────────────────────────────────────────
feature_cols <- get_feature_columns(splits$train)

# ── Step 4: Train a Random Forest ─────────────────────────────────────────────
# The RF is trained on all 48 sites at once — it will learn correction patterns
# that generalise across both regions and all microhabitat types.
# The model settings are chosen on the validation weeks.
rf_model <- train_rf(splits$train[, feature_cols], splits$train$residual,
                     val_X = splits$val[, feature_cols], val_y = splits$val$residual,
                     seed  = SEED)

# ── Step 5: Train an LSTM neural network ──────────────────────────────────────
# Normalise, then reshape the data into 2-hour windows per logger.
# ts_names_col ensures that windows do not bridge the gap between different loggers.
scaled    <- lstm_scaling(splits$train, splits$val, splits$test)
lstm_data <- lstm_specific_preprocessing(scaled$train, scaled$val, scaled$test,
                                          window_size  = 2,
                                          ts_names_col = SITE_COL)
lstm_model <- train_lstm(lstm_data$train_dict$X, lstm_data$train_dict$y,
                          lstm_data$val_dict$X,   lstm_data$val_dict$y,
                          n_units    = 32,
                          n_layers   = 1,
                          dropout    = 0.0,
                          lr         = 0.005,
                          epochs     = 20,     # fewer epochs than beach — desert patterns are simpler
                          batch_size = 256,    # larger batch to handle the bigger dataset efficiently
                          patience   = 10,
                          seed       = SEED)

# ── Step 6: Align test sets ───────────────────────────────────────────────────
# Filter the RF test set to only the time points where the LSTM also predicted,
# so that RMSE values from both models are computed on identical rows.
rf_test <- align_test_sets(splits$test, lstm_data$test_dict, lstm_data$index_info, SITE_COL)

# ── Step 7: Evaluate both models, site by site ────────────────────────────────
results <- list()

for (site in unique(rf_test[[SITE_COL]])) {
  mask <- rf_test[[SITE_COL]] == site
  m    <- evaluate_correction(rf_model, rf_test[mask, feature_cols],
                               rf_test$residual[mask], rf_test$predicted[mask],
                               model_type = "rf")
  results[[length(results) + 1]] <- results_row("RF", site, m)
}

for (i in seq_along(lstm_data$index_info$datasets)) {
  site <- lstm_data$index_info$datasets[i]
  idx  <- lstm_data$index_info$test_indices[[i]] + 1
  m    <- evaluate_correction(lstm_model,
                               lstm_data$test_dict$X[idx, , , drop = FALSE],
                               lstm_data$test_dict$y[idx],
                               lstm_data$test_dict$base_pred[idx],
                               model_type = "lstm")
  results[[length(results) + 1]] <- results_row("LSTM_2h", site, m)
}

results_df <- do.call(rbind, results)

# Derive region and microhabitat from the site ID naming convention (e.g. "Bush_M_T_1_W")
results_df$region       <- ifelse(grepl("_T_", results_df$site), "Tzeelim", "Mishmar")
results_df$microhabitat <- ifelse(grepl("Bush",  results_df$site), "Bush",    "Rock")

# ── Step 8: Save ──────────────────────────────────────────────────────────────
write.csv(results_df,
          file.path(RESULTS_DIR, "desert_pooled_results.csv"),
          row.names = FALSE)
save_correction_model(rf_model, scaler = NULL, feature_cols = feature_cols,
                       path = file.path(RESULTS_DIR, "rf_pooled_model.rds"))
save_correction_model(lstm_model, scaler = scaled$scaler, feature_cols = feature_cols,
                       path = file.path(RESULTS_DIR, "lstm_pooled_model.rds"))

cat("\nAverage performance by region and microhabitat:\n")
print(aggregate(cbind(rmse_base, rmse_corr, improvement_pct) ~ model + region + microhabitat,
                results_df, mean))
cat("\nNote: To generate figures, run plot_scenario_6.R (requires ggplot2, gridExtra, ggpubr, cowplot).\n")
cat("=== Scenario 6 complete ===\n")
