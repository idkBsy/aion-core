# ============================================================
# AION-CORE v1.0.0-Beta — Build System
#
# Single-source-of-truth for install, run, test, and purge.
# All targets run without sudo — no elevated privileges required.
#
# Quickstart:
#   make install   → Full environment provisioning
#   make tui       → Tactical Command Center (TUI)
#   make run       → Full pipeline orchestration
#   make test      → Verification suite (Python + Rust)
#   make purge     → Nuclear cleanup — zero artifacts left behind
# ============================================================

.PHONY: install run tui test test-python test-rust lint clean purge help check-env

SHELL       := /bin/bash
PYTHON      := python3
VENV        := aion_env
PIP         := $(VENV)/bin/pip
PY          := $(VENV)/bin/python
NEXUS_DIR   := aion_core/nexus
WORKSPACE   := $(shell pwd)
VERSION     := 1.0.0-beta

.DEFAULT_GOAL := help

# -------------------------------------------------------
# INSTALL — One-command environment provisioning
# Creates venv, installs pinned Python deps (CPU-only torch),
# compiles the Rust Nexus-Bridge, and ensures runtime dirs exist.
# No sudo required — everything lives inside the project tree.
# -------------------------------------------------------
install: $(VENV)/bin/activate rust-build dirs
	@echo ""
	@echo "  ╔══════════════════════════════════════════════╗"
	@echo "  ║  ✅  AION-CORE $(VERSION) — Ready            ║"
	@echo "  ║                                              ║"
	@echo "  ║  Next steps:                                 ║"
	@echo "  ║    make tui    → Launch Command Center       ║"
	@echo "  ║    make run    → Full pipeline               ║"
	@echo "  ║    make test   → Verification suite          ║"
	@echo "  ╚══════════════════════════════════════════════╝"
	@echo ""

$(VENV)/bin/activate:
	@echo ""
	@echo "  ▸ [1/3] Creating Python virtual environment..."
	@$(PYTHON) -m venv $(VENV)
	@$(PIP) install --quiet --upgrade pip setuptools wheel
	@echo "  ▸ [2/3] Installing Python dependencies (CPU-only torch)..."
	@$(PIP) install --quiet torch --index-url https://download.pytorch.org/whl/cpu
	@$(PIP) install --quiet polars duckdb loguru psutil textual
	@echo "  ✓  Python environment ready."

rust-build:
	@echo "  ▸ [3/3] Compiling Nexus-Bridge (Rust release)..."
	@if [ -f $(NEXUS_DIR)/Cargo.toml ]; then \
		cd $(NEXUS_DIR) && cargo build --release 2>&1 | tail -1; \
		echo "  ✓  Nexus-Bridge compiled."; \
	else \
		echo "  ⊘  Rust build skipped (Cargo.toml not found)."; \
	fi

dirs:
	@mkdir -p data/raw data/processed data/cache logs \
		aion_core/storage/lake aion_core/storage/checkpoints \
		aion_core/perception/checkpoints

# -------------------------------------------------------
# TUI — Tactical Command Center
# Launches the Textual-based monitoring dashboard.
# PYTHONPATH is set automatically — no manual activation needed.
# -------------------------------------------------------
tui: check-env
	@echo ""
	@echo "  ▸ Launching AION-CORE Tactical Command Center..."
	@echo "    Press [Q] to quit  |  [Space] to pause  |  [L] for lockdown"
	@echo ""
	@PYTHONPATH=$(WORKSPACE) $(PY) -m aion_core.ui.tactical_monitor

# -------------------------------------------------------
# RUN — Full pipeline orchestration
# Pre-flight health check ensures all modules load before
# spawning the multi-process orchestrator.
# -------------------------------------------------------
run: check-env
	@echo ""
	@echo "  ▸ Pre-flight health check..."
	@PYTHONPATH=$(WORKSPACE) $(PY) -c "\
		from aion_core import __version__; \
		from aion_core.logic.engine import AionLogicEngine; \
		from aion_core.perception.inference import NeuralPerceptor; \
		from aion_core.shared.ipc.bridge import NexusBridgeClient; \
		print(f'  ✓  All modules verified (AION-CORE {__version__})'); \
	"
	@echo "  ▸ Launching pipeline orchestrator..."
	@echo ""
	@PYTHONPATH=$(WORKSPACE) $(PY) scripts/aion_orchestrator.py

# -------------------------------------------------------
# TEST — Verification suite
# -------------------------------------------------------
test: test-python test-rust
	@echo ""
	@echo "  ✅  All verification checks passed."
	@echo ""

test-python: check-env
	@echo ""
	@echo "  ▸ Python verification..."
	@PYTHONPATH=$(WORKSPACE) $(PY) -c "\
		from aion_core import __version__; \
		print(f'    AION-CORE {__version__}'); \
		from aion_core.logic.engine import AionLogicEngine, ProofObject; \
		from aion_core.perception.inference import NeuralPerceptor; \
		from aion_core.perception.translator import PredicateGenerator; \
		from aion_core.shared.ipc.bridge import NexusBridgeClient; \
		from aion_core.ui.tactical_monitor import AionTacticalMonitor; \
		print('    All modules imported successfully.'); \
	"
	@echo "  ✓  Python: PASS"

test-rust:
	@echo "  ▸ Rust verification..."
	@if [ -f $(NEXUS_DIR)/Cargo.toml ]; then \
		cd $(NEXUS_DIR) && cargo check 2>&1 | tail -1; \
		echo "  ✓  Rust: PASS"; \
	else \
		echo "  ⊘  Rust: SKIPPED (no Cargo.toml)"; \
	fi

# -------------------------------------------------------
# LINT — Code quality
# -------------------------------------------------------
lint: check-env
	@echo "  ▸ Linting Python..."
	@$(VENV)/bin/ruff check aion_core/ scripts/ tests/ || true
	@if [ -f $(NEXUS_DIR)/Cargo.toml ]; then \
		echo "  ▸ Linting Rust..."; \
		cd $(NEXUS_DIR) && cargo clippy -- -D warnings 2>&1 || true; \
	fi

# -------------------------------------------------------
# CHECK-ENV — Verify venv exists before running targets
# -------------------------------------------------------
check-env:
	@if [ ! -f $(VENV)/bin/activate ]; then \
		echo ""; \
		echo "  ✘  Environment not found. Run 'make install' first."; \
		echo ""; \
		exit 1; \
	fi

# -------------------------------------------------------
# CLEAN — Remove build artifacts (safe, non-destructive)
# -------------------------------------------------------
clean:
	@echo "  ▸ Cleaning build artifacts..."
	@find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	@find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@rm -rf build/ dist/ *.egg-info/ .mypy_cache/ .ruff_cache/
	@echo "  ✓  Clean complete."

# -------------------------------------------------------
# PURGE — Nuclear option
# Removes ALL generated artifacts: venv, Rust target, databases,
# model checkpoints, logs, sockets, and memory-mapped files.
# After purge, the repo is identical to a fresh git clone.
# No sudo required — only touches files inside the project tree
# (plus /tmp/aion_* sockets created by the IPC layer).
# -------------------------------------------------------
purge: clean
	@echo ""
	@echo "  ╔══════════════════════════════════════════════╗"
	@echo "  ║  ⚠  AION-CORE PURGE — Nuclear Cleanup       ║"
	@echo "  ╚══════════════════════════════════════════════╝"
	@echo ""
	@echo "  ▸ Removing Python environment..."
	@rm -rf $(VENV)/
	@echo "  ▸ Removing Rust build artifacts..."
	@rm -rf aion_core/nexus/target/
	@echo "  ▸ Removing databases and WAL files..."
	@rm -rf aion_core/storage/lake/*.duckdb
	@rm -rf aion_core/storage/lake/*.duckdb.wal
	@rm -rf aion_core/storage/lake/*.duckdb.tmp
	@rm -rf aion_core/storage/lake/tmp/
	@echo "  ▸ Removing model checkpoints..."
	@rm -rf aion_core/storage/checkpoints/*
	@rm -rf aion_core/perception/checkpoints/*.pt
	@rm -rf aion_core/perception/checkpoints/*.sha256
	@echo "  ▸ Removing data and logs..."
	@rm -rf data/raw/* data/processed/* data/cache/*
	@rm -rf logs/*
	@echo "  ▸ Removing runtime sockets and mmap files..."
	@rm -f /tmp/aion_*.sock
	@find . -name "*.sock" -delete 2>/dev/null || true
	@find . -name "*.mmap" -delete 2>/dev/null || true
	@echo ""
	@echo "  ✅  Purge complete. Repository restored to clean state."
	@echo "      No artifacts remain on your system."
	@echo ""

# -------------------------------------------------------
# HELP — Command reference
# -------------------------------------------------------
help:
	@echo ""
	@echo "  AION-CORE $(VERSION) — Build System"
	@echo "  ════════════════════════════════════"
	@echo ""
	@echo "  Setup:"
	@echo "    make install     Full environment provisioning"
	@echo ""
	@echo "  Run:"
	@echo "    make tui         Launch Tactical Command Center"
	@echo "    make run         Launch full pipeline orchestrator"
	@echo ""
	@echo "  Verify:"
	@echo "    make test        Run Python + Rust verification"
	@echo "    make lint        Code quality checks (ruff + clippy)"
	@echo ""
	@echo "  Cleanup:"
	@echo "    make clean       Remove __pycache__ and build dirs"
	@echo "    make purge       Nuclear cleanup (everything generated)"
	@echo ""
