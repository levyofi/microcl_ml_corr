# =============================================================================
# test_microclCorr_fresh_system.R
#
# Windows version of test_microclCorr_fresh_system.sh. It is plain R, so it
# also runs on macOS and Linux.
#
# Verifies, on a clean machine, the claims made in the response letter about
# the microclCorr package:
#   1. tarball contents and DESCRIPTION metadata
#   2. the tarball installs locally with remotes::install_local()
#   3. exports, examples, sample data and a small Random Forest workflow
#   4. setup_tensorflow() never installs anything without consent
#   5. R CMD check --no-manual gives 0 errors, 0 warnings, 0 notes
#   6. (optional, --with-lstm) the TensorFlow setup really works
#
# Usage (Command Prompt or PowerShell):
#   Rscript test_microclCorr_fresh_system.R [--with-lstm] [--keep] [PATH]
# or double-click test_microclCorr_fresh_system.bat, which finds Rscript.
#
#   PATH         the tarball, or a folder that contains it (for example the
#                unzipped download from the anonymous repository).
#                Default: the current folder, then the folder of this script.
#   --with-lstm  also run setup_tensorflow(install_if_missing = TRUE). This
#                creates the Python virtualenv "microcl_env" on this machine
#                and downloads TensorFlow (slow, several hundred MB).
#   --keep       keep the temporary work folder (R library, logs) afterwards.
#
# Requirements: R >= 4.1.0 and internet access to CRAN. Rtools is not needed
# (the package has no compiled code). pandoc is needed for the vignette part
# of R CMD check; without it that part is skipped.
#
# All R packages are installed into a temporary library, so the machine's own
# R library is not modified. Exit status is 0 only if every test passes.
# =============================================================================

# Expected values (these are the numbers quoted in the response letter).
EXPECTED_EXPORTS      <- 21L
EXPECTED_SAMPLE_ROWS  <- 504L
EXPECTED_TEST_BLOCKS  <- 16L
EXPECTED_EXPECTATIONS <- 75L
MAX_INSTALLED_MB      <- 5

args      <- commandArgs(trailingOnly = TRUE)
with_lstm <- "--with-lstm" %in% args
keep      <- "--keep" %in% args
paths     <- args[!startsWith(args, "--")]

full_args  <- commandArgs(trailingOnly = FALSE)
script_arg <- sub("^--file=", "", full_args[startsWith(full_args, "--file=")])
script_dir <- if (length(script_arg)) dirname(normalizePath(script_arg[1])) else getwd()

n_pass <- 0L; n_fail <- 0L; n_skip <- 0L
pass <- function(desc) { n_pass <<- n_pass + 1L; cat("  PASS  ", desc, "\n", sep = "") }
fail <- function(desc) { n_fail <<- n_fail + 1L; cat("  FAIL  ", desc, "\n", sep = "") }
skip <- function(desc) { n_skip <<- n_skip + 1L; cat("  SKIP  ", desc, "\n", sep = "") }
section <- function(title) cat("\n== ", title, " ==\n", sep = "")
ok <- function(desc, expr) {
  res <- tryCatch(isTRUE(expr), error = function(e) {
    cat("        error: ", conditionMessage(e), "\n", sep = ""); FALSE
  })
  if (res) pass(desc) else fail(desc)
  invisible(res)
}
finish <- function(status = NULL) {
  cat(sprintf("\n== Summary ==\n  %d passed, %d failed, %d skipped\n", n_pass, n_fail, n_skip))
  if (exists("work") && dir.exists(work)) {
    if (keep || n_fail > 0) cat("\nWork folder kept: ", work, "\n", sep = "")
    else unlink(work, recursive = TRUE, force = TRUE)
  }
  quit(save = "no", status = if (is.null(status)) as.integer(n_fail > 0) else status)
}

# ---------------------------------------------------------------------------
section("0. Prerequisites")
# ---------------------------------------------------------------------------
if (getRversion() >= "4.1.0") {
  pass(sprintf("R version is >= 4.1.0 (%s, %s)", getRversion(), R.version$platform))
} else {
  fail(sprintf("R version is >= 4.1.0 (found %s)", getRversion()))
  cat("Cannot continue with this R version.\n"); finish(2L)
}

find_tarball <- function(p) {
  if (file.exists(p) && !dir.exists(p)) return(p)
  hits <- list.files(p, pattern = "^microclCorr_.*\\.tar\\.gz$", full.names = TRUE)
  if (!length(hits)) {
    sub_dirs <- list.dirs(p, recursive = FALSE)
    hits <- unlist(lapply(sub_dirs, list.files, pattern = "^microclCorr_.*\\.tar\\.gz$",
                          full.names = TRUE))
  }
  if (length(hits)) hits[1] else NA_character_
}
candidates <- if (length(paths)) paths[1] else unique(c(getwd(), script_dir))
tarball <- NA_character_
for (p in candidates) {
  tarball <- find_tarball(p)
  if (!is.na(tarball)) break
}
if (is.na(tarball)) {
  cat("No microclCorr_*.tar.gz found in: ", paste(candidates, collapse = ", "),
      "\nPass the tarball or its folder as an argument.\n", sep = "")
  quit(save = "no", status = 2L)
}
tarball <- normalizePath(tarball, winslash = "/")
pass(paste("found tarball:", tarball))

work <- file.path(tempdir(), paste0("microclCorr_test_", format(Sys.time(), "%Y%m%d_%H%M%S")))
lib  <- file.path(work, "Rlib"); src <- file.path(work, "src"); chk <- file.path(work, "check")
for (d in c(lib, src, chk)) dir.create(d, recursive = TRUE, showWarnings = FALSE)
work <- normalizePath(work, winslash = "/"); lib <- normalizePath(lib, winslash = "/")
src  <- normalizePath(src, winslash = "/");  chk <- normalizePath(chk, winslash = "/")

# The temporary library comes first, for this process and for child processes.
.libPaths(c(lib, .libPaths()))
Sys.setenv(R_LIBS = paste(lib, Sys.getenv("R_LIBS"), sep = .Platform$path.sep))
# Keep a CRAN mirror that is already configured (for example the binary
# repository of a Docker image); otherwise use the main CRAN mirror.
if (is.na(getOption("repos")["CRAN"]) || getOption("repos")["CRAN"] %in% c("", "@CRAN@")) {
  options(repos = c(CRAN = "https://cloud.r-project.org"))
}
if (.Platform$OS.type == "windows") options(pkgType = "binary")  # no Rtools needed

# ---------------------------------------------------------------------------
section("1. Tarball contents and metadata")
# ---------------------------------------------------------------------------
utils::untar(tarball, exdir = src)
pkg <- file.path(src, "microclCorr")
if (!ok("tarball unpacks to microclCorr/", file.exists(file.path(pkg, "DESCRIPTION")))) finish()

for (f in c("FUNCTIONS.md", "LICENSE.md", "keras.json")) {
  ok(paste("top level does not contain", f), !file.exists(file.path(pkg, f)))
}
ok("no leftover .aux/.log files in vignettes/",
   length(list.files(file.path(pkg, "vignettes"), pattern = "\\.(aux|log)$")) == 0)

desc <- read.dcf(file.path(pkg, "DESCRIPTION"))
field <- function(x) if (x %in% colnames(desc)) unname(desc[1, x]) else ""
deps  <- paste(field("Depends"), field("Imports"), field("Suggests"), field("LinkingTo"))
ok("DESCRIPTION: maintainer email present", grepl("anonymous@example.com", field("Authors@R"), fixed = TRUE))
ok("DESCRIPTION: Depends R (>= 4.1.0)",     grepl("R (>= 4.1.0)", field("Depends"), fixed = TRUE))
ok("DESCRIPTION: RoxygenNote 8.1.0",        identical(field("RoxygenNote"), "8.1.0"))
ok("DESCRIPTION: markdown roxygen enabled", grepl("markdown = TRUE", field("Roxygen"), fixed = TRUE))
ok("DESCRIPTION: VignetteBuilder knitr",    identical(field("VignetteBuilder"), "knitr"))
ok("DESCRIPTION: only ranger is imported",  identical(trimws(field("Imports")), "ranger"))
ok("DESCRIPTION: keras3 and tensorflow are in Suggests",
   grepl("keras3", field("Suggests")) && grepl("tensorflow", field("Suggests")))
ok("NicheMapR is not a declared dependency", !grepl("NicheMapR", deps))
ok("dplyr, data.table and Remotes are absent from DESCRIPTION",
   !grepl("dplyr|data\\.table", deps) && !("Remotes" %in% colnames(desc)))
ok("compiled vignette is in inst/doc/",
   file.exists(file.path(pkg, "inst", "doc", "microclCorr-workflow.html")))
ok("LICENSE is valid DCF with YEAR and COPYRIGHT HOLDER", {
  lic <- read.dcf(file.path(pkg, "LICENSE"))
  all(c("YEAR", "COPYRIGHT HOLDER") %in% colnames(lic))
})
ok("R/evaluate.R is ASCII only", {
  bytes <- readBin(file.path(pkg, "R", "evaluate.R"), "raw",
                   file.size(file.path(pkg, "R", "evaluate.R")))
  all(bytes < as.raw(0x80))
})

test_lines <- unlist(lapply(list.files(file.path(pkg, "tests", "testthat"), pattern = "\\.R$",
                                       full.names = TRUE), readLines, warn = FALSE))
n_blocks <- sum(grepl("test_that(", test_lines, fixed = TRUE))
n_expect <- length(unlist(regmatches(test_lines, gregexpr("expect_[a-z_]+\\(", test_lines))))
ok(sprintf("test blocks: found %d, letter says %d", n_blocks, EXPECTED_TEST_BLOCKS),
   n_blocks == EXPECTED_TEST_BLOCKS)
ok(sprintf("expectations: found %d, letter says %d", n_expect, EXPECTED_EXPECTATIONS),
   n_expect == EXPECTED_EXPECTATIONS)

# ---------------------------------------------------------------------------
section("2. Local installation (as in the README)")
# ---------------------------------------------------------------------------
cat("  Installing into a temporary library: ", lib, "\n", sep = "")
installed <- tryCatch({
  if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", lib = lib, quiet = TRUE)
  # Exactly what the README tells a reviewer to run:
  remotes::install_local(tarball, lib = lib, upgrade = "never", quiet = TRUE)
  requireNamespace("microclCorr", lib.loc = lib, quietly = TRUE) &&
    requireNamespace("ranger", quietly = TRUE)
}, error = function(e) { cat("        error: ", conditionMessage(e), "\n", sep = ""); FALSE })
if (isTRUE(installed)) {
  pass("remotes::install_local() installs microclCorr and ranger")
} else {
  fail("remotes::install_local() installs microclCorr and ranger")
  cat("\nInstallation failed, stopping.\n"); finish()
}

inst_files <- list.files(file.path(lib, "microclCorr"), recursive = TRUE, full.names = TRUE)
size_mb <- sum(file.size(inst_files)) / 1024^2
ok(sprintf("installed size is %.1f MB (limit %g MB)", size_mb, MAX_INSTALLED_MB),
   size_mb <= MAX_INSTALLED_MB)

# ---------------------------------------------------------------------------
section("3. Package behaviour")
# ---------------------------------------------------------------------------
suppressPackageStartupMessages(library(microclCorr, lib.loc = lib))

exports <- getNamespaceExports("microclCorr")
ok(sprintf("%d exported functions (found %d)", EXPECTED_EXPORTS, length(exports)),
   length(exports) == EXPECTED_EXPORTS)

rd <- tools::Rd_db("microclCorr", lib.loc = lib)
rd_tags <- function(x) vapply(x, attr, "", "Rd_tag")
has_examples <- function(fn) {
  hit <- Filter(function(x) fn %in% unlist(lapply(x[rd_tags(x) == "\\alias"], as.character)), rd)
  length(hit) == 1 && any(rd_tags(hit[[1]]) == "\\examples")
}
no_ex <- exports[!vapply(exports, has_examples, logical(1))]
ok(paste0("every exported function has examples",
          if (length(no_ex)) paste0(" (missing: ", paste(no_ex, collapse = ", "), ")") else ""),
   length(no_ex) == 0)
ok("vignette is installed", nrow(vignette(package = "microclCorr", lib.loc = lib)$results) >= 1)

data(microclimate_sample, package = "microclCorr")
ok(sprintf("microclimate_sample has %d rows", EXPECTED_SAMPLE_ROWS),
   nrow(microclimate_sample) == EXPECTED_SAMPLE_ROWS)

# Unified in-memory data.frame and CSV input (AE comment on L110)
ok("load_prepared_data() accepts both an in-memory data.frame and a CSV path", {
  prepared_df <- load_prepared_data(microclimate_sample, datetime_col = "time",
                                    microhabitat_col = "microhabitat")
  tmp_csv <- tempfile(fileext = ".csv")
  on.exit(unlink(tmp_csv), add = TRUE)
  utils::write.csv(microclimate_sample, tmp_csv, row.names = FALSE)
  prepared_csv <- load_prepared_data(tmp_csv, includes_index = FALSE,
                                     datetime_col = "time",
                                     microhabitat_col = "microhabitat")
  is.data.frame(prepared_df) && nrow(prepared_df) > 0 && isTRUE(all.equal(prepared_df, prepared_csv))
})

# The train_rf() example quoted in the response letter
feat_cols <- c("TAREF", "RH", "VREF", "SOLR")
rf <- NULL
ok("train_rf() example from the letter runs", {
  rf <- train_rf(microclimate_sample[1:300, feat_cols],
                 microclimate_sample$residual[1:300],
                 num_trees = 5, tune = FALSE)
  inherits(rf, "ranger")
})
ok("Random Forest correction lowers RMSE on held-out rows", {
  test <- microclimate_sample[301:nrow(microclimate_sample), ]
  test <- test[stats::complete.cases(test[, c(feat_cols, "residual")]), ]
  pred_resid <- predict(rf, test[, feat_cols])$predictions
  rmse <- function(x) sqrt(mean(x^2))
  before <- rmse(test$residual); after <- rmse(test$residual - pred_resid)
  cat(sprintf("        RMSE before %.2f, after %.2f\n", before, after))
  is.finite(after) && after < before
})

# AE comment 5: nothing may be installed without consent.
snapshot <- function() {
  ip <- installed.packages()
  paste(ip[, "Package"], ip[, "Version"], ip[, "LibPath"])
}
before_pkgs <- snapshot()
ok("check_lstm_environment(error = FALSE) returns TRUE/FALSE without installing", {
  r <- check_lstm_environment(error = FALSE)
  is.logical(r) && length(r) == 1
})
ok("setup_tensorflow(install_if_missing = NA) is rejected",
   inherits(try(setup_tensorflow(install_if_missing = NA), silent = TRUE), "try-error"))
for (mode in list(NULL, FALSE)) {
  label <- if (is.null(mode)) "default (non-interactive)" else "install_if_missing = FALSE"
  res <- tryCatch(
    suppressMessages(setup_tensorflow(envname = "microclCorr_no_such_env", install_if_missing = mode)),
    error = function(e) e)
  if (inherits(res, "error")) {
    ok(sprintf("setup_tensorflow(), %s: stops with instructions instead of installing", label),
       grepl("install_if_missing = TRUE", conditionMessage(res), fixed = TRUE))
  } else {
    pass(sprintf("setup_tensorflow(), %s: TensorFlow already configured on this machine, nothing to install", label))
  }
}
ok("no R package was installed or changed by the calls above", identical(before_pkgs, snapshot()))

# ---------------------------------------------------------------------------
section("4. R CMD check --no-manual")
# ---------------------------------------------------------------------------
cat("  Installing the suggested packages needed for the check (temporary library)...\n")
suggests <- c("testthat", "knitr", "rmarkdown", "reticulate", "keras3", "tensorflow")
is_there <- function(p) vapply(p, requireNamespace, logical(1), quietly = TRUE)
missing_pk <- suggests[!is_there(suggests)]
if (length(missing_pk)) try(install.packages(missing_pk, lib = lib, quiet = TRUE), silent = TRUE)
still <- suggests[!is_there(suggests)]
if (length(still)) fail(paste("suggested packages could be installed (missing:", paste(still, collapse = ", "), ")"))

check_args <- "--no-manual"
has_pandoc <- nzchar(Sys.which("pandoc")) || nzchar(Sys.getenv("RSTUDIO_PANDOC")) ||
  isTRUE(tryCatch(rmarkdown::pandoc_available(), error = function(e) FALSE))
if (!has_pandoc) {
  skip("pandoc not found: vignette rebuild is left out of the check")
  check_args <- c(check_args, "--ignore-vignettes")
}

cat("  Running R CMD check ", paste(check_args, collapse = " "), " (this takes a minute or two)...\n", sep = "")
old_wd <- setwd(chk)
check_out <- file.path(chk, "check.out")
system2(file.path(R.home("bin"), "R"), c("CMD", "check", check_args, shQuote(tarball)),
        stdout = check_out, stderr = check_out)
setwd(old_wd)
out <- if (file.exists(check_out)) readLines(check_out, warn = FALSE) else character()
status <- trimws(tail(grep("^Status:", out, value = TRUE), 1))
if (identical(status, "Status: OK")) {
  pass("R CMD check: 0 errors, 0 warnings, 0 notes")
} else {
  fail(paste("R CMD check:", if (length(status)) status else "did not finish"))
  cat(head(grep("ERROR|WARNING|NOTE", out, value = TRUE), 20), sep = "\n")
  keep <- TRUE
}
rout <- file.path(chk, "microclCorr.Rcheck", "tests", "testthat.Rout")
if (file.exists(rout)) {
  smry <- tail(grep("^\\[ FAIL", readLines(rout, warn = FALSE), value = TRUE), 1)
  ok(paste("unit tests:", if (length(smry)) smry else "no summary"),
     length(smry) == 1 && grepl("FAIL 0 ", smry, fixed = TRUE))
  if (length(smry) == 1 && !grepl("SKIP 0 ", smry, fixed = TRUE)) {
    skip(paste("some unit tests were skipped on this machine:", smry))
  }
} else {
  fail("unit tests ran during the check")
}

# ---------------------------------------------------------------------------
section("5. LSTM / TensorFlow setup")
# ---------------------------------------------------------------------------
if (with_lstm) {
  cat("  Running setup_tensorflow(install_if_missing = TRUE). This can take several minutes...\n")
  lstm_script <- file.path(work, "lstm.R"); lstm_log <- file.path(work, "lstm.log")
  writeLines(c(
    "suppressPackageStartupMessages(library(microclCorr))",
    "setup_tensorflow(install_if_missing = TRUE)",
    "stopifnot(isTRUE(check_lstm_environment(error = FALSE)))"
  ), lstm_script)
  # A fresh R process, so the environment is picked up as a new user would see it.
  rc <- system2(file.path(R.home("bin"), "Rscript"), shQuote(lstm_script),
                stdout = lstm_log, stderr = lstm_log)
  if (identical(rc, 0L)) {
    pass("setup_tensorflow(install_if_missing = TRUE) gives a working LSTM environment")
  } else {
    fail("setup_tensorflow(install_if_missing = TRUE) gives a working LSTM environment")
    cat(tail(readLines(lstm_log, warn = FALSE), 15), sep = "\n"); keep <- TRUE
  }
} else {
  skip("LSTM setup not tested (re-run with --with-lstm to test it)")
}

finish()
