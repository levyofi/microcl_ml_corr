# Test container for microclCorr

A Docker container that tests the package on a clean Linux system, starting from nothing and installing everything the way a new user would.

The image contains only R (latest release), system libraries, pandoc and Python. It has no R packages beyond base R, no `microclCorr` and no TensorFlow. Each run installs them, so the installation itself is tested every time. Internet access is required.

The container always tests Linux, whatever computer it runs on. For Windows and macOS, see the GitHub Actions workflow in `.github/workflows/r.yml`.

## Build

From the repository root:

```bash
docker build -f docker/Dockerfile -t microclcorr-test .
```

To test a specific R version instead of the latest release:

```bash
docker build -f docker/Dockerfile --build-arg R_VERSION=4.5.1 -t microclcorr-test .
```

Older `rocker/r-ver` tags use a dated CRAN snapshot, so their packages can be too old for the package (it needs `reticulate >= 1.42.0`).

## Run

Quick mode (default):

```bash
docker run --rm microclcorr-test
```

Full mode (all eight scenarios):

```bash
docker run --rm microclcorr-test --full
```

To keep the logs, mount a folder:

```bash
docker run --rm -v "$PWD/docker_logs:/work/logs" microclcorr-test --full
```

Other options:

- `--scenarios "3 7"` runs only the listed scenarios.
- `--skip-checks` skips the package checks.

The exit status is 0 only if every stage passes.

## Stages

| Stage | What it does | Quick | Full |
|---|---|---|---|
| 1. Install package | Confirms the system is clean, then follows the README: `remotes::install_local("microclCorr_0.1.0.tar.gz")` | yes | yes |
| 2. Package checks | Runs `.github/test_microclCorr_fresh_system.R`: tarball contents, exports and examples, `setup_tensorflow()` safeguards, `R CMD check --no-manual` | yes | yes |
| 3. No silent install | Calls `setup_tensorflow()` with its default in a non-interactive session and confirms it stops with instructions and installs nothing | yes | yes |
| 4. TensorFlow install | Calls `setup_tensorflow(install_if_missing = TRUE)`, then confirms in a new R session that `check_lstm_environment()` passes and TensorFlow loads | yes | yes |
| Scenario 1 | Valley, single loggers, Random Forest and LSTM | yes | yes |
| Scenarios 2 to 8 | The remaining example scenarios | no | yes |

A scenario passes if its script exits without error and prints its `=== Scenario N complete ===` line. The container prints each scenario's own summary so the numbers can be compared with the paper by eye. Small differences from the published values are expected, because the TensorFlow build and hardware differ.

## Notes

- The container has no GPU, so LSTM training runs on the CPU.
- The example datasets (`inst/extdata/`) are copied into the image, so the scenarios do not download data. The R packages and TensorFlow are downloaded on every run.
- Docker Desktop limits the memory available to containers (Settings, Resources). The pooled desert scenarios may need more than the default.
