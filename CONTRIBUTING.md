# Contributing to AION-CORE

Thank you for your interest in contributing to AION-CORE — neuro-symbolic framework for real-time security inference.

## Development Environment

### Prerequisites

| Tool | Version | Purpose |
|---|---|---|
| Python | 3.12+ | Core inference & logic engine |
| Rust | Stable (1.75+) | Nexus-Bridge orchestrator |
| DuckDB CLI | Latest | Data lake management |
| Linux | Fedora 40+ / Ubuntu 22.04+ | Target OS |

### Setup

```bash
# Clone and install (automated — no manual pip/cargo steps)
git clone https://github.com/idkBsy/aion-core.git
cd aion-core
make install

# Set IPC secret (required for production, optional for development)
export AION_IPC_SECRET=$(openssl rand -hex 32)
```

### Environment Variables

| Variable | Required | Description |
|---|---|---|
| `AION_IPC_SECRET` | Production | 32-byte hex secret for UDS authentication |
| `XDG_RUNTIME_DIR` | Auto-detected | UDS socket directory |
| `RUST_LOG` | Optional | Rust log level (info, debug, trace) |

## Code Standards

### Python
- **Type Hints:** All functions must have complete type annotations.
- **Docstrings:** Google-style docstrings on all public classes and methods.
- **Data Models:** Use `@dataclass(frozen=True, slots=True)` for immutable data.
- **Logging:** Use `loguru` with structured key-value formatting.
- **Thread Safety:** All shared state protected by `threading.Lock`.
- **Memory:** Respect the 4GB memory budget — use streaming/lazy operations.

### Rust
- **Error Handling:** No `.unwrap()` in production code — use `?` or explicit `match`.
- **Async:** All I/O must be `tokio::spawn`-ed with proper shutdown propagation.
- **Channel Safety:** Always handle `TrySendError::Full` — never silent drop.

### SQL (DuckDB)
- **Schema Versioning:** All migrations must increment `schema_version`.
- **Indices:** Add covering indices for any new query patterns.
- **Constraints:** Use `CHECK` constraints for data integrity.

## Pull Request Process

1. **Branch:** Create a feature branch from `main` (e.g., `feat/neural-perceptor`).
2. **Test:** Run `make test` to verify all Python and Rust checks pass.
3. **Rust Check:** Run `cargo check` and `cargo clippy` with zero warnings.
4. **Schema:** If modifying `schema.sql`, test against a fresh DuckDB instance.
5. **Documentation:** Update `TECHNICAL_SPECS.md` if adding new components.
6. **PR:** Submit with a clear description of the changes.

## Architecture Overview

```
┌─────────────────────┐
│   Nexus-Bridge       │ (Rust: UDS + DuckDB Writer)
│   nexus/src/main.rs  │
└────────┬────────────┘
         │ UDS (nonce auth)
┌────────▼────────────┐
│  Neural Perceptor    │ (Python: TCN + INT8 Quantization)
│  perception/         │
└────────┬────────────┘
         │ Symbolic Predicates
┌────────▼────────────┐
│  Logic Engine        │ (Python: Tree-Walk Evaluator + XAI)
│  logic/engine.py     │
└────────┬────────────┘
         │ Proof Objects
┌────────▼────────────┐
│  Tactical Monitor    │ (Python: Textual TUI)
│  ui/tactical_monitor │
└─────────────────────┘
```

## Testing

```bash
# Full verification suite
make test

# Stress test (20K packets)
PYTHONPATH=. python tests/stress_test_p3.py

# Rust checks
cd aion_core/nexus && cargo check && cargo clippy

# TUI smoke test
make tui
```

## License

MIT License. See [LICENSE](LICENSE) for details.
