# Test container for the microclCorr R package: a clean Linux system.
#
# The image contains only R, system libraries, pandoc and Python. It has no
# R packages beyond base R, no microclCorr and no TensorFlow. Everything else
# is installed when the container runs, so the installation itself is tested.
#
# Build (from the repository root):
#   docker build -f docker/Dockerfile -t microclcorr-test .
# Run:
#   docker run --rm microclcorr-test          # quick mode
#   docker run --rm microclcorr-test --full   # all eight scenarios
# See docker/README.md for details.

# The latest R release, with current CRAN packages, as a new user would have.
# Older rocker/r-ver tags are pinned to a dated CRAN snapshot whose packages
# can be too old (the package needs reticulate >= 1.42.0). To test another
# R version: docker build --build-arg R_VERSION=4.5.1 ...
ARG R_VERSION=latest
FROM rocker/r-ver:${R_VERSION}

ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    TF_CPP_MIN_LOG_LEVEL=2

# pandoc: vignette step of R CMD check.
# python3-venv: needed by setup_tensorflow() to create its virtualenv.
# The -dev libraries are needed when R packages are compiled from source.
RUN apt-get update && apt-get install -y --no-install-recommends \
      pandoc python3 python3-venv python3-pip python3-dev \
      libcurl4-openssl-dev libssl-dev libxml2-dev libpng-dev libuv1-dev \
      ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Compile R packages in parallel. This is a speed setting only; no package is
# installed in the image.
RUN echo 'options(Ncpus = max(1L, parallel::detectCores() - 1L))' >> "$(R RHOME)/etc/Rprofile.site"

WORKDIR /work

# The tarball, the test script, the example scenarios and their datasets.
# The scenario scripts use paths relative to the repository root, so the
# layout is kept. Nothing is installed here.
COPY microclCorr_0.1.0.tar.gz ./
COPY .github/test_microclCorr_fresh_system.R .github/
COPY inst/extdata inst/extdata
COPY inst/examples inst/examples
COPY docker/run_tests.sh /usr/local/bin/run_tests.sh
# Strip Windows line endings in case the repository was cloned on Windows
# with automatic CRLF conversion; otherwise the script would not start.
RUN sed -i 's/\r$//' /usr/local/bin/run_tests.sh && chmod +x /usr/local/bin/run_tests.sh

ENTRYPOINT ["/usr/local/bin/run_tests.sh"]
