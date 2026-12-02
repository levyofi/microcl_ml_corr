# scenario_2_beach_single_logger/plot_scenario_2.R
# Diagnostic plot generation for Scenario 2: Coastal Beach (Ashkelon 15 m)

library(ggplot2)
library(ggpubr)
library(gridExtra)
library(cowplot)

# Load the package and the shared helper functions. The helper file is looked
# for in the working directory, its parent, inst/examples, and the installed
# package, so this script can be sourced from the package root, from
# inst/examples, from this scenario's folder, or from any project folder.
library(microclCorr)
if (!exists("find_scenario_dir")) {
  helpers_candidates <- c(
    "examples_utility_functions.R",
    file.path("..", "examples_utility_functions.R"),
    file.path("inst", "examples", "examples_utility_functions.R"),
    system.file("examples", "examples_utility_functions.R", package = "microclCorr")
  )
  helpers_file <- helpers_candidates[nzchar(helpers_candidates) & file.exists(helpers_candidates)][1]
  if (is.na(helpers_file)) {
    stop("Could not locate examples_utility_functions.R.", call. = FALSE)
  }
  source(helpers_file)
  library(keras3)
  library(reticulate)
}

cat("\n=== Scenario 2: Coastal Beach (Ashkelon 15 m) ===\n")
# Folder that holds results/ (written by run_scenario_2.R); figures are saved there too.
SCENARIO_DIR <- find_scenario_dir("scenario_2_beach_single_logger")
RESULTS_DIR  <- file.path(SCENARIO_DIR, "results")

SITE      <- "Ashkelon 15 m"
SITE_COL  <- "time_series_site"
DATA_PATH <- get_example_data("Beach_data_preprocessed.csv")

data <- load_prepared_csv_data(DATA_PATH, is_continuous_microhabitat = FALSE,
                               datetime_format = "%Y-%m-%d %H:%M:%S",
                               includes_index  = TRUE)
if ("microhabitat_sun" %in% names(data)) data$microhabitat_sun <- NULL
data <- data[data[[SITE_COL]] == SITE &
             data$time > as.POSIXct("2025-05-25", tz = "UTC") &
             data$time < as.POSIXct("2025-08-26", tz = "UTC"), ]

temp_stats_s2 <- logger_temp_stats(data, paste0("Beach - ", SITE))
write.csv(temp_stats_s2, file.path(RESULTS_DIR, "logger_temp_stats.csv"), row.names = FALSE)

# Same split seed as run_scenario_2.R, so the figures show the held-out week
# and not rows the saved models were trained on.
splits <- split_train_val_test(data, train_pct = 0.75, val_pct = 0.125,
                                block_days = 7, use_blocks = TRUE, seed = SPLIT_SEED)
feature_cols <- get_feature_columns(splits$train)
scaled       <- lstm_scaling(splits$train, splits$val, splits$test)
lstm_2h      <- lstm_specific_preprocessing(scaled$train, scaled$val, scaled$test,
                                             window_size = 2, ts_names_col = SITE_COL)
rf_test        <- align_test_sets(splits$test, lstm_2h$test_dict,
                                   lstm_2h$index_info, SITE_COL)
X_test_lstm    <- lstm_2h$test_dict$X
base_test_lstm <- lstm_2h$test_dict$base_pred

rf_bundle   <- load_correction_model(file.path(RESULTS_DIR, "rf_model.rds"))
lstm_bundle <- load_correction_model(file.path(RESULTS_DIR, "lstm_model.rds"))

full_df <- build_pred_df(rf_test, rf_bundle$feature_cols, rf_bundle$model,
                          base_test_lstm, lstm_bundle$model, X_test_lstm)
full_df <- full_df[order(full_df$time), ]

label_s2 <- paste0("Coastal Beach (", SITE, ")")

ggsave(file.path(SCENARIO_DIR, "prediction_examples_beach.png"),
       make_pred_plot(head(full_df, 96), paste0(label_s2, " — First 96 Hours"),
                      show_legend = TRUE),
       width = 8, height = 4.5, dpi = 300, bg = "white")

ggsave(file.path(SCENARIO_DIR, "residual_histogram_beach.png"),
       make_residual_hist(full_df, label_s2, strip_text_size = 11),
       width = 7, height = 10, dpi = 300, bg = "white")

ds_s2 <- compute_daily_stats(full_df)
cat("  Saved all outputs (Scenario 2 Beach)\n")
