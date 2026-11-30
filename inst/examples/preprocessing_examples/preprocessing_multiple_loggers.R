# preprocessing_multiple_loggers.R
#
# Step-by-step data preparation for MULTIPLE loggers (pooled workflow).
# Corresponds to the right panel of Figure 1 in the manuscript.
#
# Input files (in data/):
#   data/example_loggers/             — folder with one CSV per field logger
#   data/example_nichemapr_multiple.csv — NicheMapR predictions for all sites (one file)
#
# Output:
#   data/aligned_pooled.csv           — stacked merged file ready for microclCorr

library(microclCorr)

# ── 1. Load NicheMapR predictions (one file for all loggers) ───────────────────

data_dir <- system.file("examples", "preprocessing_examples", "data", package = "microclCorr")
if (!nzchar(data_dir) || !dir.exists(data_dir)) {
  data_dir <- if (dir.exists("data")) "data" else file.path("inst", "examples", "preprocessing_examples", "data")
}

nm_path <- file.path(data_dir, "example_nichemapr_multiple.csv")
nm <- read.csv(nm_path)
nm$time <- as.POSIXct(nm$time, tz = "UTC")
cat("NicheMapR rows:", nrow(nm), "| sites:", length(unique(nm$site_id)), "\n")

# ── 2. Load and process each logger CSV ────────────────────────────────────────

logger_dir   <- file.path(data_dir, "example_loggers")
logger_files <- list.files(logger_dir, pattern = "\\.csv$", full.names = TRUE)
cat("Found", length(logger_files), "logger files\n")

aligned_list <- lapply(logger_files, function(f) {

  logger <- read.csv(f)
  logger$time <- as.POSIXct(logger$time, tz = "UTC")

  # Step 1: align this logger to its NicheMapR predictions
  site <- unique(logger$site_id)
  nm_site <- nm[nm$site_id == site, ]
  merged <- merge(logger, nm_site, by = c("time", "site_id"), all = FALSE)

  # Step 2: compute residual = measured - predicted
  merged$residual <- merged$shade_temp - merged$predicted

  # Step 3: microhabitat column is already present ('microhabitat')
  #         Add it explicitly if your data does not have it:
  # merged$microhabitat <- "shade"   # or "sun", "rock", etc.

  # Step 4: site_id column already present (used as-is)

  cat("  Site:", site, "| rows:", nrow(merged), "\n")
  merged
})

# ── 3. Step 5: stack all loggers into one file ─────────────────────────────────

aligned_pooled <- do.call(rbind, aligned_list)
cat("Total pooled rows:", nrow(aligned_pooled),
    "| sites:", length(unique(aligned_pooled$site_id)), "\n")

# ── 4. Save pooled file ─────────────────────────────────────────────────────────

out_dir  <- if (dir.exists(data_dir) && file.access(data_dir, 2) == 0) data_dir else getwd()
out_path <- file.path(out_dir, "aligned_pooled.csv")
write.csv(aligned_pooled, out_path, row.names = FALSE)
cat("Pooled CSV saved to:", out_path, "\n")

# ── 5. Verify with microclCorr loader ──────────────────────────────────────────
# Option A: Load directly from the in-memory data.frame using load_prepared_data()
prep_df <- load_prepared_data(aligned_pooled)
cat("Loaded in-memory   — rows:", nrow(prep_df), "| columns:", ncol(prep_df), "\n")
cat("Sites in loaded data:", paste(unique(prep_df$site_id), collapse = ", "), "\n")

# Option B: Or load from the saved CSV (via load_prepared_data() or load_prepared_csv_data())
loaded_df <- load_prepared_data(out_path, includes_index = FALSE)
cat("Loaded from CSV    — rows:", nrow(loaded_df), "| columns:", ncol(loaded_df), "\n")
cat("Sites in loaded data:", paste(unique(loaded_df$site_id), collapse = ", "), "\n")

