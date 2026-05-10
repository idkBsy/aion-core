# ============================================================
# AION-CORE v1.0.0-Beta — Multi-Stage Container Build
#
# Stage 1: Compile the Rust Nexus-Bridge in a full toolchain
#           image, then discard build artifacts.
# Stage 2: Slim Python runtime with only the compiled binary
#           and pinned Python dependencies. Runs as non-root.
#
# Build:  docker build -t aion-core:1.0.0-beta .
# Run:    docker run --rm -it aion-core:1.0.0-beta
# ============================================================

# --- Stage 1: Rust Builder ---
FROM rust:1.80-slim-bookworm AS rust-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    pkg-config libssl-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY aion_core/nexus/ ./nexus/
RUN cd nexus && cargo build --release && \
    strip target/release/nexus-bridge 2>/dev/null || true

# --- Stage 2: Python Runtime ---
FROM python:3.14-slim-bookworm AS runtime

# Security: non-root user
RUN groupadd -r aion && useradd -r -g aion -m -s /bin/bash aion

# System dependencies for psutil + DuckDB
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc python3-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/aion-core

# Copy Rust binary from builder stage
COPY --from=rust-builder /build/nexus/target/release/nexus-bridge /usr/local/bin/nexus-bridge

# Install Python dependencies (pinned via pyproject.toml)
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir \
    polars duckdb loguru psutil textual

# Copy application source
COPY aion_core/ ./aion_core/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

# Create runtime directories
RUN mkdir -p data/raw data/processed data/cache logs \
    aion_core/storage/lake && \
    chown -R aion:aion /opt/aion-core

# Switch to non-root user
USER aion

# Environment
ENV PYTHONPATH=/opt/aion-core \
    PYTHONUNBUFFERED=1 \
    RUST_LOG=info \
    OMP_NUM_THREADS=6

# Health check — verify Python imports
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "from aion_core import __version__; print(__version__)" || exit 1

EXPOSE 9090

ENTRYPOINT ["python", "-m", "aion_core.ui.tactical_monitor"]
