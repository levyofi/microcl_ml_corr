#!/usr/bin/env bash
# Entrypoint of the microclCorr test container.
#
# The container starts with no R packages, no microclCorr and no TensorFlow.
# Every run installs them, so the installation itself is tested each time
# (internet access is required).
#
#   (no arguments)     quick mode: install, package checks, TensorFlow setup,
#                      scenario 1
#   --full             quick mode plus scenarios 2 to 8
#   --scenarios "3 7"  run only these scenarios (after the other stages)
#   --skip-checks      skip the 37 package checks
#
# Logs are written to /work/logs. Mount a folder there to keep them:
#   docker run --rm -v "$PWD/docker_logs:/work/logs" microclcorr-test --full

set -u
cd /work

MODE="quick"; SCENARIOS="1"; SKIP_CHECKS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --full)        MODE="full"; SCENARIOS="1 2 3 4 5 6 7 8" ;;
    --scenarios)   shift; MODE="custom"; SCENARIOS="${1:-}" ;;
    --skip-checks) SKIP_CHECKS=1 ;;
    -h|--help)     sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *)             echo "Unknown option: $1"; exit 2 ;;
  esac
  shift
done

LOGS=/work/logs; mkdir -p "$LOGS"
NAMES=(); RESULTS=(); MINUTES=(); FAILED=0

minutes() { awk -v s="$1" 'BEGIN { printf "%.1f", s / 60 }'; }
record() {  # record "name" return-code seconds
  local status; status="$([ "$2" -eq 0 ] && echo PASS || echo FAIL)"
  NAMES+=("$1"); RESULTS+=("$status"); MINUTES+=("$(minutes "$3")")
  [ "$status" = "PASS" ] || FAILED=$((FAILED + 1))
  printf '\n>>> %s: %s (%s min)\n' "$1" "$status" "$(minutes "$3")"
}
header() { printf '\n==============================================================\n %s\n==============================================================\n' "$1"; }
run_r() {  # run_r logfile 'R code'   (shows the output and keeps a log)
  Rscript -e "$2" 2>&1 | tee "$1"
  return "${PIPESTATUS[0]}"
}

echo "microclCorr test container: $MODE mode"
echo "R $(Rscript -e 'cat(as.character(getRversion()))'), $(nproc) CPUs, $(awk '/MemTotal/ { printf "%.1f GB RAM", $2 / 1048576 }' /proc/meminfo), $(uname -m)"

# ---------------------------------------------------------------------------
header "Stage 1: clean system, then install microclCorr as the README says"
start=$SECONDS
run_r "$LOGS/install.log" '
  options(repos = c(CRAN = getOption("repos")[["CRAN"]]))
  extra <- setdiff(rownames(installed.packages()),
                   rownames(installed.packages(priority = c("base", "recommended"))))
  cat("R packages present beyond base R:", if (length(extra)) paste(extra, collapse = ", ") else "none", "\n")
  if (length(intersect(extra, c("microclCorr", "ranger", "reticulate", "keras3", "tensorflow"))))
    stop("the container is not clean")
  # The README instructions:
  if (!requireNamespace("remotes", quietly = TRUE)) install.packages("remotes", quiet = TRUE)
  remotes::install_local("microclCorr_0.1.0.tar.gz", upgrade = "never", quiet = TRUE)
  library(microclCorr)
  stopifnot(requireNamespace("ranger", quietly = TRUE))
  cat("Installed microclCorr", as.character(packageVersion("microclCorr")),
      "and ranger", as.character(packageVersion("ranger")), "\n")
'
record "Install package" $? $((SECONDS - start))
INSTALL_OK=${RESULTS[${#RESULTS[@]}-1]}
if [ "$INSTALL_OK" != "PASS" ]; then
  echo "The package could not be installed; the remaining stages are skipped."
  SCENARIOS=""; SKIP_CHECKS=1
fi

# ---------------------------------------------------------------------------
if [ "$SKIP_CHECKS" -eq 0 ]; then
  header "Stage 2: package checks (metadata, behaviour, R CMD check)"
  start=$SECONDS
  Rscript .github/test_microclCorr_fresh_system.R . 2>&1 | tee "$LOGS/package_checks.log"
  record "Package checks" "${PIPESTATUS[0]}" $((SECONDS - start))
fi

# ---------------------------------------------------------------------------
LSTM_OK=1
if [ "$INSTALL_OK" = "PASS" ]; then
  header "Stage 3: setup_tensorflow() does not install without consent"
  start=$SECONDS
  run_r "$LOGS/tensorflow_consent.log" '
    suppressPackageStartupMessages(library(microclCorr))
    snapshot <- function() sort(rownames(installed.packages()))
    before <- snapshot()
    cat("LSTM environment present before setup:", check_lstm_environment(error = FALSE), "\n")
    stopifnot(!isTRUE(check_lstm_environment(error = FALSE)))
    res <- tryCatch(setup_tensorflow(), error = function(e) e)
    stopifnot(inherits(res, "error"))
    cat("\nsetup_tensorflow() in a non-interactive session stopped with:\n\n",
        conditionMessage(res), "\n\n", sep = "")
    stopifnot(grepl("install_if_missing = TRUE", conditionMessage(res), fixed = TRUE))
    stopifnot(identical(before, snapshot()))
    cat("No R package was installed.\n")
  '
  record "No silent install" $? $((SECONDS - start))

  header "Stage 4: setup_tensorflow(install_if_missing = TRUE) installs everything"
  start=$SECONDS
  run_r "$LOGS/tensorflow_install.log" '
    suppressPackageStartupMessages(library(microclCorr))
    setup_tensorflow(install_if_missing = TRUE)
  ' && run_r "$LOGS/tensorflow_verify.log" '
    # A new R session, as a user would have after the one-time setup.
    suppressPackageStartupMessages(library(microclCorr))
    stopifnot(isTRUE(check_lstm_environment(error = FALSE)))
    check_lstm_environment()
    tf <- reticulate::import("tensorflow")
    cat("\nTensorFlow", tf$`__version__`, "| keras3", as.character(packageVersion("keras3")),
        "| reticulate", as.character(packageVersion("reticulate")), "\n")
    cat(reticulate::py_config()$python, "\n")
  '
  LSTM_OK=$?
  record "TensorFlow install" "$LSTM_OK" $((SECONDS - start))
fi

# ---------------------------------------------------------------------------
for n in $SCENARIOS; do
  script="$(ls inst/examples/scenario_"${n}"_*/run_scenario_"${n}".R 2>/dev/null | head -n 1)"
  if [ -z "$script" ]; then
    header "Scenario $n: script not found"; record "Scenario $n" 1 0; continue
  fi
  header "Scenario $n: $(basename "$(dirname "$script")") (Random Forest and LSTM)"
  if [ "$LSTM_OK" -ne 0 ]; then
    echo "Skipped: the LSTM environment is not working."; record "Scenario $n" 1 0; continue
  fi
  log="$LOGS/scenario_${n}.log"
  start=$SECONDS
  # Full output goes to the log; the summary is shown here.
  Rscript "$script" > "$log" 2>&1
  rc=$?
  elapsed=$((SECONDS - start))
  if [ "$rc" -eq 0 ] && grep -q "=== Scenario ${n} complete ===" "$log"; then
    if grep -q "Performance summary" "$log"; then
      sed -n '/Performance summary/,/^$/p' "$log" | head -n 12
    else
      tail -n 20 "$log"
    fi
    record "Scenario $n" 0 "$elapsed"
  else
    echo "Last lines of $log:"; tail -n 25 "$log"
    record "Scenario $n" 1 "$elapsed"
  fi
done

# ---------------------------------------------------------------------------
header "Summary ($MODE mode)"
printf '%-22s %-6s %s\n' "Stage" "Result" "Minutes"
for i in "${!NAMES[@]}"; do
  printf '%-22s %-6s %s\n' "${NAMES[$i]}" "${RESULTS[$i]}" "${MINUTES[$i]}"
done
if [ "$FAILED" -eq 0 ]; then echo; echo "ALL STAGES PASSED"; else echo; echo "$FAILED STAGE(S) FAILED"; fi
[ "$FAILED" -eq 0 ]
