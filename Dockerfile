# Reproducible environment for the Telvax ML Benchmark on a bare x86-64 host
# with an NVIDIA GPU (RTX 5090). Requires the host NVIDIA driver and
# nvidia-container-toolkit; see README.md ("Bare machine setup").
#
# Override CUDA_IMAGE if the host driver is older than CUDA 13:
#   docker build --build-arg CUDA_IMAGE=nvidia/cuda:12.8.0-devel-ubuntu24.04 ...
ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive
ARG TELVAX_TAG=8e4cec4f124e551c023b73030ebc688d15d9dd49
ARG INSTALL_JULIA=1
ARG INSTALL_MOJO=1
ARG JULIA_VERSION=1.11.5

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    CARGO_INCREMENTAL=0 \
    CARGO_BUILD_JOBS=4 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:/opt/telvax/bin:/opt/julia/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake clang pkg-config libssl-dev \
      git curl ca-certificates python3 python3-venv python3-pip \
      jq htop numactl \
    && rm -rf /var/lib/apt/lists/*

# --- Python: Polars, NumPy, scikit-learn, PyTorch CUDA 13 ------------------
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install numpy==2.5.5 pyarrow polars scikit-learn \
    && /opt/venv/bin/pip install --index-url https://download.pytorch.org/whl/cu130 \
         torch==2.10.0+cu130

# --- Rust nightly + Telvax CLI pinned to the benchmark commit --------------
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --default-toolchain nightly --profile minimal
ENV PATH=/root/.cargo/bin:$PATH
RUN git clone https://github.com/telvax/telvax.git /opt/telvax-src \
    && cd /opt/telvax-src \
    && git checkout ${TELVAX_TAG} \
    && cargo build --locked -p telvax_cli -p telvax_pkg \
    && mkdir -p /opt/telvax/bin \
    && cp target/debug/telvax target/debug/tvpm /opt/telvax/bin/ \
    && /opt/telvax/bin/telvax --version

# --- Julia (optional, default on) -----------------------------------------
RUN if [ "$INSTALL_JULIA" = "1" ]; then \
      curl -fsSL -o /tmp/julia.tar.gz \
        "https://julialang-s3.julialang.org/bin/linux/x64/${JULIA_VERSION%.*}/julia-${JULIA_VERSION}-linux-x86_64.tar.gz" \
      && mkdir -p /opt/julia \
      && tar -xzf /tmp/julia.tar.gz -C /opt/julia --strip-components=1 \
      && rm -f /tmp/julia.tar.gz \
      && /opt/julia/bin/julia --version; \
    fi

# --- Mojo (optional, default on; installed via pip, no Modular token needed) ---
RUN if [ "$INSTALL_MOJO" = "1" ]; then \
      /opt/venv/bin/pip install mojo==1.3.0; \
    fi

WORKDIR /workspace/benchmark
COPY . /workspace/benchmark
RUN chmod +x scripts/*.sh

# Prebuild the Rust core so compilation is outside timed runs.
RUN cd /workspace/benchmark/implementations/rust && cargo build --release --locked
# Instantiate and precompile Julia dependencies (skipped when INSTALL_JULIA=0).
RUN if [ "$INSTALL_JULIA" = "1" ]; then \
      julia --project=/workspace/benchmark/implementations/julia -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'; \
    fi

ENTRYPOINT ["/workspace/benchmark/scripts/docker-entrypoint.sh"]
CMD ["bash"]
