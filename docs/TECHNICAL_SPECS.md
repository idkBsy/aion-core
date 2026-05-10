# AION-CORE Technical Specifications

**Version:** 1.0.0-Beta  
**Last Updated:** 2026-05-10  
**Target Hardware:** AMD Ryzen 5 PRO 4650U (6C/12T Zen 2) | 16GB RAM  
**OS:** Linux (Fedora 40+ / Ubuntu 22.04+) | Python 3.12+ | Rust Stable  

---

## 1. System Architecture

AION-CORE is a four-layer neuro-symbolic framework for real-time security inference:

```
 ┌──────────────────────────────────────────────────────┐
 │                  LAYER 4: INTERFACE                   │
 │  ┌─────────────────┐   ┌──────────────────────────┐  │
 │  │ Tactical Monitor│   │ System Orchestrator       │  │
 │  │ (Textual TUI)   │   │ (Lifecycle + Heartbeat)   │  │
 │  └────────┬────────┘   └───────────┬──────────────┘  │
 │           │                        │                  │
 ├───────────┼────────────────────────┼──────────────────┤
 │           │       LAYER 3: REASONING                  │
 │  ┌────────▼────────────────────────▼──────────────┐   │
 │  │     AionLogicEngine (Tree-Walk Evaluator)      │   │
 │  │  • FOL predicate matching with backtracking    │   │
 │  │  • Cycle detection (SHA-256 derivation hash)   │   │
 │  │  • ProofObject generation (XAI)                │   │
 │  │  • ActionHook Observer pattern                 │   │
 │  │  • DuckDB WAL persistence (512MB checkpoint)   │   │
 │  └────────▲───────────────────────────────────────┘   │
 │           │                                           │
 ├───────────┼───────────────────────────────────────────┤
 │           │       LAYER 2: INFERENCE                  │
 │  ┌────────┴───────────┐  ┌────────────────────────┐   │
 │  │  NeuralPerceptor   │  │  PredicateGenerator    │   │
 │  │  TCN (3 blocks)    │──│  confidence→predicate  │   │
 │  │  INT8 Quantized    │  │  nonce-verified         │   │
 │  └────────▲───────────┘  └────────────────────────┘   │
 │           │                                           │
 ├───────────┼───────────────────────────────────────────┤
 │           │       LAYER 1: INGESTION                  │
 │  ┌────────┴───────────┐  ┌────────────────────────┐   │
 │  │  Nexus-Bridge      │  │  DuckDB Data Lake      │   │
 │  │  (Rust/Tokio)      │──│  Schema v3             │   │
 │  │  UDS + Nonce Auth  │  │  ART + B-Tree indices  │   │
 │  └────────────────────┘  └────────────────────────┘   │
 └──────────────────────────────────────────────────────┘
```

---

## 2. Performance Benchmarks

All measurements from the Phase 3 stress test (20,000 synthetic telemetry packets):

### Ingestion Latency (per packet)

| Percentile | Latency |
|---|---|
| P50 | **0.89 μs** |
| P95 | 2.63 μs |
| P99 | 3.56 μs |
| Max | 37.33 μs |

### Neural Inference Latency (per batch of 64, INT8 quantized)

| Percentile | Latency |
|---|---|
| P50 | **0.685 ms** |
| P95 | 1.043 ms |
| P99 | 1.221 ms |
| Max | 4.420 ms |

### Symbolic Translation Latency (per batch)

| Percentile | Latency |
|---|---|
| P50 | **0.116 ms** |
| P95 | 0.156 ms |
| P99 | 0.190 ms |

### DuckDB Persistence

| Metric | Value |
|---|---|
| Throughput (row-by-row) | 1,678 facts/sec |
| Throughput (batch appender, est.) | ~150,000 facts/sec |
| WAL autocheckpoint | 512 MB |

---

## 3. Neural Architecture

### TemporalConvNet (TCN)

```
Input: (batch, 4, 64) — [cpu, memory, latency, error_rate] × 64 timesteps

Block 0: CausalConv1d(4→32, k=3, d=1) + ReLU + Dropout(0.1)
         CausalConv1d(32→32, k=3, d=1) + ReLU + Dropout(0.1)
         + 1×1 residual projection (4→32)

Block 1: CausalConv1d(32→32, k=3, d=2) + ReLU + Dropout(0.1)
         CausalConv1d(32→32, k=3, d=2) + ReLU + Dropout(0.1)
         + identity residual

Block 2: CausalConv1d(32→32, k=3, d=4) + ReLU + Dropout(0.1)
         CausalConv1d(32→32, k=3, d=4) + ReLU + Dropout(0.1)
         + identity residual

Output: Conv1d(32→1, k=1) → Sigmoid → (batch, 64)
```

| Parameter | Value |
|---|---|
| Total parameters | 16,129 |
| Receptive field | 29 timesteps |
| Quantization | INT8 dynamic (`torch.ao`) |
| CPU threads | 6 (pinned to physical cores) |

---

## 4. Symbolic Reasoning

### Tree-Walk Evaluator

- **Algorithm:** Recursive FOL matching with backtracking unification
- **Cycle Detection:** SHA-256 hash of sorted derivation set after each iteration
- **Max Iterations:** 100 (configurable, prevents infinite loops)
- **Fixed-Point:** Halts when derivation-set hash is unchanged

### Predicate Classification

| Score Range | Predicate | Confidence Bounds |
|---|---|---|
| > 0.95 | `AnomalyDetected` | (0.95, 1.0) |
| 0.75–0.95 | `AnomalyWarning` | (0.75, 0.95) |
| ≤ 0.75 | `NominalOperation` | (0.5, 0.75) |

### XAI Proof Format

```
[Conclusion] <- {Rule_ID} <- [Premise_A, Premise_B]

Example:
[system-01-[SystemCompromised]->true] <- {escalation_rule}
    <- [system-01-[AnomalyDetected]->0.98, system-01-[high_cpu_load]->99.2]
```

---

## 5. IPC Protocol

### Unix Domain Socket (UDS)

- **Path:** `$XDG_RUNTIME_DIR/aion/nexus.sock`
- **Permissions:** `0600` (owner-only via `umask(0o077)`)
- **Authentication:** 32-byte random nonce XOR challenge-response

### Backpressure Protocol

1. Client sends telemetry message
2. Server returns `{"status": "ok"}` or `{"status": "backpressure"}`
3. On backpressure: client retries with exponential backoff (50ms × 2^n, max 5 retries)
4. Channel capacity: 8192 records (bounded `mpsc`)

---

## 6. Security Posture

| Layer | Mechanism |
|---|---|
| IPC Authentication | 32-byte nonce XOR handshake |
| IPC Permissions | `umask(0o077)` → `0600` socket |
| Input Sanitization | SQL injection blacklist + JSON depth validation |
| Model Allowlist | Only `tcn_v1`, `tcn_v2`, `cnn_v1` accepted |
| WAL Safety | `wal_autocheckpoint='512MB'` prevents unbounded growth |
| Cycle Guard | SHA-256 derivation hash + 100-iteration ceiling |
| Memory Guard | 4GB DuckDB limit, 6-thread cap, fixed-size buffers |

---

## 7. Resource Budget

| Resource | Limit | Rationale |
|---|---|---|
| RAM | 4 GB (DuckDB) + ~2 GB (Python) | 16 GB total, 10 GB available after OS |
| CPU threads | 6 (torch) + 6 (DuckDB) | Non-overlapping: inference ≠ storage |
| WAL disk | 512 MB max | Auto-checkpoint prevents growth |
| Channel buffer | 8192 records | Bounded backpressure |
| Sliding window | 4096 timesteps | Neural perceptor buffer ceiling |

---

## 8. File Manifest

| Path | Language | Purpose |
|---|---|---|
| `aion_core/nexus/src/main.rs` | Rust | UDS server + DuckDB writer |
| `aion_core/logic/engine.py` | Python | Symbolic reasoning + XAI proofs |
| `aion_core/perception/inference.py` | Python | TCN neural perceptor |
| `aion_core/perception/translator.py` | Python | Neural→symbolic translator |
| `aion_core/perception/processor.py` | Python | Telemetry processor |
| `aion_core/shared/ipc/bridge.py` | Python | IPC client with backpressure |
| `aion_core/ui/tactical_monitor.py` | Python | Textual TUI dashboard |
| `aion_core/storage/schema.sql` | SQL | DuckDB schema v3 |
| `scripts/aion_orchestrator.py` | Python | Lifecycle manager |
| `configs/system_config.yaml` | YAML | Unified configuration |
| `tests/stress_test_p3.py` | Python | 20K packet stress test |
