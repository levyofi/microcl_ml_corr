# ---- microclCorr: Shared Utilities ----

#' Default column names used throughout the package
#' @importFrom stats complete.cases runif setNames
#' @importFrom utils askYesNo install.packages read.csv
#' @keywords internal
.default_cols <- list(
  datetime = "time",
  target = "residual",
  prediction = "predicted",
  microhabitat = "microhabitat",
  ts_names = "time_series_doc",
  avoid = c(
    "time_series_doc", "time_series_site", "TIME", "time",
    "location", "site_id"
  )
)

.onLoad <- function(libname, pkgname) {
  # Block reticulate and keras3 from automatically downloading/installing packages via uv or ephemeral venvs
  if (Sys.getenv("RETICULATE_AUTOCONFIGURE") == "") {
    Sys.setenv(RETICULATE_AUTOCONFIGURE = "FALSE")
  }
  if (Sys.getenv("RETICULATE_USE_MANAGED_VENV") == "") {
    Sys.setenv(RETICULATE_USE_MANAGED_VENV = "no")
  }
}

#' Check if LSTM environment and required packages are configured
#'
#' Checks whether the required R packages (\code{reticulate}, \code{tensorflow},
#' and \code{keras3}) and a Python environment with TensorFlow and Keras are
#' installed and available. If any component is missing, it either stops execution
#' with an informative message (default) or returns \code{FALSE}. An existing
#' Python 3 (>= 3.9) installation is required on the system and is not installed
#' by this function.
#'
#' @param error Logical. If \code{TRUE} (default), raises an error explaining how
#'   to configure the environment. If \code{FALSE}, returns \code{FALSE} silently.
#' @return Invisible TRUE if the environment is ready; FALSE if not ready and \code{error = FALSE}.
#' @examples
#' \dontrun{
#' # As an assertion (stops if not ready):
#' check_lstm_environment()
#'
#' # As a conditional check:
#' if (check_lstm_environment(error = FALSE)) {
#'   message("LSTM environment is ready!")
#' }
#' }
#' @export
check_lstm_environment <- function(error = TRUE) {
  # Explicitly ensure auto-configuration and auto-downloading are disabled
  Sys.setenv(RETICULATE_AUTOCONFIGURE = "FALSE")
  Sys.setenv(RETICULATE_USE_MANAGED_VENV = "no")

  missing_pkgs <- c()
  if (!requireNamespace("reticulate", quietly = TRUE)) missing_pkgs <- c(missing_pkgs, "reticulate")
  if (!requireNamespace("tensorflow", quietly = TRUE)) missing_pkgs <- c(missing_pkgs, "tensorflow")
  if (!requireNamespace("keras3", quietly = TRUE)) missing_pkgs <- c(missing_pkgs, "keras3")

  if (requireNamespace("reticulate", quietly = TRUE)) {
    retic_ver <- tryCatch(utils::packageVersion("reticulate"), error = function(e) NULL)
    if (!is.null(retic_ver) && retic_ver < "1.42.0") {
      if (error) {
        stop(
          "Package 'reticulate' version ", as.character(retic_ver),
          " is installed/loaded, but version >= 1.42.0 is required by 'tensorflow' and 'keras3'.\n",
          "Please run:\n",
          "  install.packages('reticulate')\n",
          "and RESTART your R session before proceeding.",
          call. = FALSE
        )
      } else {
        return(FALSE)
      }
    }
  }

  if (length(missing_pkgs) > 0) {
    if (error) {
      stop(
        "Running LSTM models requires the following R packages: ",
        paste(missing_pkgs, collapse = ", "), ".\n",
        "Please run setup_tensorflow() first to install and configure your environment.",
        call. = FALSE
      )
    } else {
      return(FALSE)
    }
  }

  # If RETICULATE_PYTHON is not set, check if microcl_env exists
  if (Sys.getenv("RETICULATE_PYTHON") == "" && reticulate::virtualenv_exists("microcl_env")) {
    py <- tryCatch(reticulate::virtualenv_python("microcl_env"), error = function(e) NULL)
    if (!is.null(py) && file.exists(py)) {
      Sys.setenv(RETICULATE_PYTHON = py)
    }
  }

  has_backend <- tryCatch(
    {
      suppressWarnings({
        if (!reticulate::py_available(initialize = TRUE)) {
          return(FALSE)
        }
        reticulate::py_module_available("keras") || reticulate::py_module_available("tensorflow")
      })
    },
    error = function(e) FALSE
  )

  if (!has_backend) {
    if (error) {
      stop(
        "A Python environment with 'tensorflow' and 'keras' is required to run LSTM models.\n",
        "Please run setup_tensorflow() first to configure and install your TensorFlow environment.",
        call. = FALSE
      )
    } else {
      return(FALSE)
    }
  }

  invisible(TRUE)
}

#' Check if keras3 and required backend are installed without auto-installing packages
#' @param check_backend Logical. Whether to verify the Python backend is available.
#' @keywords internal
check_keras3 <- function(check_backend = TRUE) {
  check_lstm_environment()
}

#' Check if tensorflow is installed
#' @keywords internal
check_tensorflow <- function() {
  check_lstm_environment()
}

#' Save a correction model to disk
#'
#' Saves a trained correction model (Random Forest or LSTM) and its metadata
#' to a single \code{.rds} file. Random Forest models are serialized natively.
#' LSTM (Keras) models are saved to a temporary file, serialized as raw binary
#' bytes, and embedded directly inside the \code{.rds} file, avoiding dead
#' Python pointers and providing a self-contained bundle across R sessions.
#'
#' @param model Trained model (ranger or keras)
#' @param scaler List with min/max from scaling (default NULL for Random Forest)
#' @param feature_cols Character vector of feature column names
#' @param path File path to save to (will create .rds file)
#' @return Invisible file path to the saved model file.
#' @examples
#' data(microclimate_sample)
#' feature_cols <- c("TAREF", "RH", "VREF", "SOLR")
#' rf <- train_rf(
#'   microclimate_sample[, feature_cols],
#'   microclimate_sample$residual,
#'   num_trees = 5, tune = FALSE
#' )
#' tmp <- tempfile(fileext = ".rds")
#' save_correction_model(rf, feature_cols = feature_cols, path = tmp)
#' unlink(tmp)
#' @export
save_correction_model <- function(model, scaler = NULL, feature_cols, path) {
  is_rf <- inherits(model, "ranger")
  model_type <- if (is_rf) "rf" else "lstm"

  keras_bytes <- NULL
  if (!is_rf) {
    check_keras3()
    keras_tmp <- tempfile(fileext = ".keras")
    keras3::save_model(model, keras_tmp)
    keras_bytes <- readBin(keras_tmp, "raw", file.info(keras_tmp)$size)
    unlink(keras_tmp)
    model <- NULL # don't embed the Python pointer
  }

  obj <- list(
    model        = model,
    keras_bytes  = keras_bytes,
    scaler       = scaler,
    feature_cols = feature_cols,
    model_type   = model_type
  )
  saveRDS(obj, path)
  invisible(path)
}

#' Load a correction model from disk
#'
#' Loads a model bundle previously saved with \code{\link{save_correction_model}}.
#' Supports both Random Forest models and LSTM models serialized as raw binary
#' bytes or sidecar \code{.keras} files.
#'
#' @param path File path to the .rds model
#' @return List with model, scaler, feature_cols, model_type
#' @examples
#' data(microclimate_sample)
#' feature_cols <- c("TAREF", "RH", "VREF", "SOLR")
#' rf <- train_rf(
#'   microclimate_sample[, feature_cols],
#'   microclimate_sample$residual,
#'   num_trees = 5, tune = FALSE
#' )
#' tmp <- tempfile(fileext = ".rds")
#' save_correction_model(rf, scaler = NULL, feature_cols = feature_cols, path = tmp)
#' loaded <- load_correction_model(tmp)
#' unlink(tmp)
#' loaded$model_type
#' @export
load_correction_model <- function(path) {
  obj <- readRDS(path)
  if (identical(obj$model_type, "lstm") || (!is.null(obj$keras_bytes)) ||
    (is.character(obj$model) && length(obj$model) > 0)) {
    check_keras3()
    if (!is.null(obj$keras_bytes)) {
      keras_tmp <- tempfile(fileext = ".keras")
      writeBin(obj$keras_bytes, keras_tmp)
      obj$model <- keras3::load_model(keras_tmp)
      unlink(keras_tmp)
    } else {
      keras_path <- sub("\\.rds$", ".keras", path)
      if (file.exists(keras_path)) {
        obj$model <- keras3::load_model(keras_path)
      } else {
        # Fallback for models saved with serialize_keras_object
        tryCatch(
          {
            obj$model <- keras3::deserialize_keras_object(obj$model)
          },
          error = function(e) {
            stop("Failed to load LSTM model. Dead python pointer and no side-by-side .keras file or embedded model bytes found.", call. = FALSE)
          }
        )
      }
    }
  } else if (identical(obj$model_type, "rf") || inherits(obj$model, "ranger")) {
    if (!isNamespaceLoaded("ranger")) {
      loadNamespace("ranger")
    }
  }
  obj
}

#' Setup TensorFlow environment
#'
#' Checks for an existing Python environment with TensorFlow and Keras, and if
#' any required R packages (`reticulate`, `tensorflow`, `keras3`) or the Python
#' environment are missing, installs and configures them after asking for user
#' confirmation in interactive sessions. An existing Python 3 (>= 3.9)
#' installation is required on the system (e.g. from python.org on Windows; on
#' Debian or Ubuntu, also `python3-venv`) and is not installed by this function.
#'
#' @param envname Name of the virtual environment to use or create (default: `"microcl_env"`).
#' @param install_if_missing Controls installation when components are missing:
#'   - `NULL` (default): in an interactive session, lists missing components and
#'     asks for confirmation once via `utils::askYesNo()` before installing; in a
#'     non-interactive session, stops with an error and manual setup instructions.
#'   - `TRUE`: installs missing R packages and creates/configures the Python
#'     virtual environment without prompting (suitable for scripts and CI).
#'   - `FALSE`: verifies the environment only and throws an error if anything is missing.
#' @return Invisible file path to the Python executable.
#' @examples
#' \dontrun{
#' setup_tensorflow()
#' }
#' @export
setup_tensorflow <- function(envname = "microcl_env", install_if_missing = NULL) {
  if (!is.null(install_if_missing) &&
    (!is.logical(install_if_missing) || length(install_if_missing) != 1L || is.na(install_if_missing))) {
    stop("'install_if_missing' must be NULL, TRUE, or FALSE.", call. = FALSE)
  }

  # Block reticulate and keras3 from automatically downloading/installing packages via uv or ephemeral venvs
  Sys.setenv(RETICULATE_AUTOCONFIGURE = "FALSE")
  Sys.setenv(RETICULATE_USE_MANAGED_VENV = "no")

  has_py_module <- function(py_bin, mod = "tensorflow") {
    if (is.null(py_bin) || !nzchar(py_bin) || !file.exists(py_bin) || file.access(py_bin, 1) != 0) {
      return(FALSE)
    }
    tryCatch(
      {
        res <- suppressWarnings(
          system2(py_bin,
            args = c("-c", sprintf("\"import %s\"", mod)),
            stdout = FALSE, stderr = FALSE
          )
        )
        identical(res, 0L)
      },
      error = function(e) FALSE
    )
  }

  py_packages <- c("tensorflow", "keras", "scipy", "pandas", "pydot", "ipython")

  # 1. Inspect R package status without side effects
  retic_installed <- requireNamespace("reticulate", quietly = TRUE)
  retic_outdated <- FALSE
  if (retic_installed) {
    retic_ver <- tryCatch(utils::packageVersion("reticulate"), error = function(e) NULL)
    if (!is.null(retic_ver) && retic_ver < "1.42.0") {
      retic_outdated <- TRUE
    }
  }

  missing_r_pkgs <- character(0)
  if (!retic_installed || retic_outdated) missing_r_pkgs <- c(missing_r_pkgs, "reticulate")
  if (!requireNamespace("tensorflow", quietly = TRUE)) missing_r_pkgs <- c(missing_r_pkgs, "tensorflow")
  if (!requireNamespace("keras3", quietly = TRUE)) missing_r_pkgs <- c(missing_r_pkgs, "keras3")

  # 2. Inspect Python environment status without side effects
  discover_python_env <- function() {
    env_py <- Sys.getenv("RETICULATE_PYTHON")
    if (nzchar(env_py)) {
      if (has_py_module(env_py, "tensorflow")) {
        return(list(
          py = env_py, source = sprintf("RETICULATE_PYTHON (%s)", env_py),
          action = "none", missing_py = character(0)
        ))
      } else {
        return(list(
          py = NULL, source = NULL, action = "invalid_reticulate_python",
          missing_py = py_packages
        ))
      }
    }

    if (!requireNamespace("reticulate", quietly = TRUE)) {
      return(list(py = NULL, source = NULL, action = "create_venv", missing_py = py_packages))
    }

    # (a) Named virtualenv
    if (tryCatch(reticulate::virtualenv_exists(envname), error = function(e) FALSE)) {
      cand_py <- tryCatch(reticulate::virtualenv_python(envname), error = function(e) NULL)
      if (has_py_module(cand_py, "tensorflow")) {
        miss_py <- py_packages[!vapply(py_packages, function(p) has_py_module(cand_py, p), logical(1))]
        if (length(miss_py) == 0) {
          return(list(
            py = cand_py, source = sprintf("virtualenv '%s' (%s)", envname, cand_py),
            action = "none", missing_py = character(0)
          ))
        } else {
          return(list(
            py = cand_py, source = sprintf("virtualenv '%s' (%s)", envname, cand_py),
            action = "install_into_venv", missing_py = miss_py
          ))
        }
      } else if (!is.null(cand_py) && file.exists(cand_py)) {
        return(list(
          py = cand_py, source = sprintf("virtualenv '%s'", envname),
          action = "install_into_venv", missing_py = py_packages
        ))
      }
    }

    # (b) Conda environments
    conda_envs <- tryCatch(reticulate::conda_list(), error = function(e) NULL)
    if (!is.null(conda_envs) && nrow(conda_envs) > 0) {
      for (i in seq_len(nrow(conda_envs))) {
        cand_py <- conda_envs$python[i]
        if (has_py_module(cand_py, "tensorflow")) {
          return(list(
            py = cand_py,
            source = sprintf("conda environment '%s' (%s)", conda_envs$name[i], cand_py),
            action = "none", missing_py = character(0)
          ))
        }
      }
    }

    # (c) Reticulate uv cache if present
    cache_root <- file.path(
      path.expand("~"), "Library", "Caches",
      "org.R-project.R", "R", "reticulate", "uv",
      "cache", "archive-v0"
    )
    if (dir.exists(cache_root)) {
      all_files <- list.files(cache_root, recursive = TRUE, full.names = TRUE)
      candidates <- all_files[grepl("/bin/python3?$", all_files)]
      for (cand_py in candidates) {
        if (has_py_module(cand_py, "tensorflow")) {
          return(list(
            py = cand_py, source = sprintf("cached python (%s)", cand_py),
            action = "none", missing_py = character(0)
          ))
        }
      }
    }

    list(py = NULL, source = NULL, action = "create_venv", missing_py = py_packages)
  }

  py_status <- discover_python_env()
  needs_install <- (length(missing_r_pkgs) > 0) || (py_status$action != "none")

  if (needs_install) {
    missing_lines <- character(0)
    if (length(missing_r_pkgs) > 0) {
      r_desc <- paste(missing_r_pkgs, collapse = ", ")
      if (retic_outdated) r_desc <- paste0(r_desc, " (reticulate >= 1.42.0 required)")
      missing_lines <- c(missing_lines, paste0("  - R package(s): ", r_desc))
    }
    if (py_status$action == "invalid_reticulate_python") {
      missing_lines <- c(
        missing_lines,
        sprintf(
          "  - Python TensorFlow environment (RETICULATE_PYTHON='%s' does not have 'tensorflow'; will configure virtualenv '%s')",
          Sys.getenv("RETICULATE_PYTHON"), envname
        )
      )
    } else if (py_status$action == "create_venv") {
      missing_lines <- c(
        missing_lines,
        sprintf(
          "  - Python virtual environment '%s' with packages: %s",
          envname, paste(py_status$missing_py, collapse = ", ")
        )
      )
    } else if (py_status$action == "install_into_venv") {
      missing_lines <- c(
        missing_lines,
        sprintf(
          "  - Python package(s) in virtualenv '%s': %s",
          envname, paste(py_status$missing_py, collapse = ", ")
        )
      )
    }

    manual_cmds <- c(
      if (length(missing_r_pkgs) > 0) {
        sprintf(
          "  install.packages(c(%s))",
          paste(sprintf("'%s'", missing_r_pkgs), collapse = ", ")
        )
      },
      if (py_status$action != "none") {
        sprintf("  reticulate::virtualenv_create('%s', packages = c('tensorflow', 'keras'))", envname)
      }
    )

    err_msg <- paste0(
      "LSTM TensorFlow setup requires the following missing components:\n",
      paste(missing_lines, collapse = "\n"), "\n\n",
      "To install them manually:\n",
      paste(manual_cmds, collapse = "\n"), "\n\n",
      "Or run setup_tensorflow(install_if_missing = TRUE) to install automatically."
    )

    if (isFALSE(install_if_missing)) {
      stop(err_msg, call. = FALSE)
    }

    if (is.null(install_if_missing)) {
      is_inter <- isTRUE(getOption("microclCorr.interactive", interactive()))
      if (!is_inter) {
        stop(
          err_msg,
          "\n(Non-interactive session detected; refusing to install without explicit install_if_missing = TRUE.)",
          call. = FALSE
        )
      }

      message(
        "setup_tensorflow() found the following missing components:\n",
        paste(missing_lines, collapse = "\n")
      )
      consent <- utils::askYesNo("Install and configure these components now?")
      if (!isTRUE(consent)) {
        stop("setup_tensorflow() cancelled by user. Nothing was installed.\n\n",
          "To install manually later:\n",
          paste(manual_cmds, collapse = "\n"),
          call. = FALSE
        )
      }
    }

    # Consent granted (either install_if_missing = TRUE or interactive 'Yes')
    if (length(missing_r_pkgs) > 0) {
      user_lib <- .libPaths()[1]
      if (file.access(user_lib, 2) != 0) {
        user_lib <- Sys.getenv("R_LIBS_USER")
        if (!nzchar(user_lib)) {
          user_lib <- file.path(
            path.expand("~"), "R",
            paste0(R.version$platform, "-library"),
            paste(R.version$major, substr(R.version$minor, 1, 1), sep = ".")
          )
        }
        if (!dir.exists(user_lib)) {
          dir.create(user_lib, recursive = TRUE, showWarnings = FALSE)
        }
        if (!user_lib %in% .libPaths()) {
          .libPaths(c(user_lib, .libPaths()))
        }
      }

      repos <- getOption("repos")
      if (is.null(repos) || !nzchar(repos["CRAN"]) || repos["CRAN"] == "@CRAN@") {
        repos <- c(CRAN = "https://cloud.r-project.org")
      }

      message("setup_tensorflow: installing missing R packages (", paste(missing_r_pkgs, collapse = ", "), ")...")
      utils::install.packages(missing_r_pkgs, lib = user_lib, repos = repos)

      still_missing <- missing_r_pkgs[!vapply(
        missing_r_pkgs,
        function(pkg) requireNamespace(pkg, lib.loc = .libPaths(), quietly = TRUE),
        logical(1)
      )]
      if (length(still_missing) > 0) {
        stop(
          "setup_tensorflow was unable to install the following R packages: ",
          paste(still_missing, collapse = ", "), ".\n",
          "Please install them manually in your R console using:\n",
          "  install.packages(c(", paste(sprintf("'%s'", still_missing), collapse = ", "), "))",
          call. = FALSE
        )
      }

      if (retic_outdated && isNamespaceLoaded("reticulate")) {
        message("\n*** NOTE: Package 'reticulate' was updated to >= 1.42.0. ***")
        message("*** Because an older version was already loaded in this R session, ***")
        message("*** please RESTART YOUR R SESSION for the update to take effect. ***\n")
      }

      # Re-check Python environments now that reticulate is available
      if (!retic_installed) {
        py_status <- discover_python_env()
      }
    }

    if (py_status$action == "invalid_reticulate_python") {
      Sys.unsetenv("RETICULATE_PYTHON")
      py_status$action <- if (reticulate::virtualenv_exists(envname)) "install_into_venv" else "create_venv"
    }

    if (py_status$action == "install_into_venv") {
      message(
        "setup_tensorflow: installing Python packages into virtualenv '", envname, "' (",
        paste(py_status$missing_py, collapse = ", "), ")..."
      )
      reticulate::virtualenv_install(envname, packages = py_status$missing_py)
      py <- reticulate::virtualenv_python(envname)
      Sys.setenv(RETICULATE_PYTHON = py)
      message("setup_tensorflow: configured virtualenv '", envname, "' (", py, ")")
    } else if (py_status$action == "create_venv") {
      message("setup_tensorflow: creating virtual environment '", envname, "' with tensorflow and keras...")
      reticulate::virtualenv_create(envname, packages = py_packages)
      py <- reticulate::virtualenv_python(envname)
      Sys.setenv(RETICULATE_PYTHON = py)
      message("setup_tensorflow: configured virtualenv '", envname, "' (", py, ")")
    } else {
      py <- py_status$py
      Sys.setenv(RETICULATE_PYTHON = py)
      message("setup_tensorflow: using ", py_status$source)
    }
  } else {
    py <- py_status$py
    Sys.setenv(RETICULATE_PYTHON = py)
    message("setup_tensorflow: using ", py_status$source)
  }

  if (Sys.getenv("KERAS_HOME") == "") {
    k_dir <- tryCatch(tools::R_user_dir("microclCorr", "config"),
      error = function(e) file.path(tempdir(), "keras_home")
    )
    if (!dir.exists(k_dir)) dir.create(k_dir, recursive = TRUE, showWarnings = FALSE)
    Sys.setenv(KERAS_HOME = k_dir)
  }

  check_lstm_environment()
  message("setup_tensorflow: environment verified and ready for LSTM models.")
  invisible(py)
}

#' Get path to an example dataset (downloading on demand if needed)
#'
#' Retrieves the path to an example dataset. If the dataset exists locally
#' in the package installation or local directory, its local path is returned.
#' Otherwise, it is downloaded on demand from the repository and cached.
#'
#' @param filename Character. Name of the dataset file (e.g. \code{"Harod_dataset.csv"},
#'   \code{"Beach_data_preprocessed.csv"}, \code{"desert_data_preprocessed.csv"},
#'   \code{"beach_splits.csv"}, \code{"desert_splits.csv"}).
#' @param dest_dir Character. Directory where downloaded files should be cached.
#'   Defaults to \code{tools::R_user_dir("microclCorr", "data")}.
#' @param base_url Character. Base URL for on-demand downloads.
#' @param force Logical. If \code{TRUE}, force re-download even if the file exists.
#' @return Character. Absolute file path to the local dataset.
#' @export
#' @examples
#' \dontrun{
#' data_path <- get_example_data("Harod_dataset.csv")
#' df <- read.csv(data_path)
#' }
get_example_data <- function(filename,
                             dest_dir = NULL,
                             base_url = "https://anonymous.4open.science/r/microcl_ml_corr-3E14/inst/extdata/",
                             force = FALSE) {
  # 1. Check if the file is bundled inside inst/extdata in installed package
  pkg_file <- system.file("extdata", filename, package = "microclCorr")
  if (!force && nzchar(pkg_file) && file.exists(pkg_file)) {
    return(normalizePath(pkg_file))
  }

  # Check local development paths relative to current working directory
  candidates <- c(
    file.path("inst", "extdata", filename),
    file.path("..", "extdata", filename),
    file.path("..", "inst", "extdata", filename),
    file.path("..", "..", "inst", "extdata", filename),
    file.path("..", "..", "extdata", filename),
    file.path("..", "..", "..", "inst", "extdata", filename),
    file.path("..", "..", "..", "extdata", filename),
    file.path("extdata", filename)
  )
  for (cand in candidates) {
    if (!force && file.exists(cand)) {
      return(normalizePath(cand))
    }
  }

  # 2. Determine cache destination directory
  if (is.null(dest_dir)) {
    dest_dir <- tryCatch(
      tools::R_user_dir("microclCorr", "data"),
      error = function(e) file.path(tempdir(), "microclCorr_data")
    )
  }

  target_file <- file.path(dest_dir, filename)
  if (!force && file.exists(target_file) && file.size(target_file) > 0) {
    return(normalizePath(target_file))
  }

  # 3. Download on demand from anonymous repository
  if (!dir.exists(dest_dir)) {
    dir.create(dest_dir, recursive = TRUE, showWarnings = FALSE)
  }

  clean_base <- sub("/+$", "", base_url)
  download_url <- paste0(clean_base, "/", filename)

  message("Downloading example dataset '", filename, "' from repository...")

  tmp_dest <- tempfile(pattern = "microcl_dl_")
  err <- tryCatch(
    {
      utils::download.file(
        url      = download_url,
        destfile = tmp_dest,
        mode     = "wb",
        quiet    = FALSE
      )
      NULL
    },
    error = function(e) e
  )

  if (!is.null(err) || !file.exists(tmp_dest) || file.size(tmp_dest) == 0) {
    if (file.exists(tmp_dest)) unlink(tmp_dest)
    stop(
      "Failed to download '", filename, "' from: ", download_url,
      if (!is.null(err)) paste0("\nError: ", err$message) else ""
    )
  }

  file.copy(tmp_dest, target_file, overwrite = TRUE)
  unlink(tmp_dest)

  message("Dataset cached at: ", normalizePath(target_file))
  normalizePath(target_file)
}
