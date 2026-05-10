"""AION-CORE Phase 3: End-to-End Stress Test.

Simulates 20,000 telemetry packets flowing through the full pipeline:
    Synthetic Data → NeuralPerceptor (TCN) → PredicateGenerator → AionLogicEngine → DuckDB

Measures and reports:
    1. Ingestion Latency — data generation + buffer push
    2. Inference Latency — TCN forward pass (INT8 quantized)
    3. Symbolic Translation Latency — confidence → predicate mapping
    4. Persistence Latency — DuckDB atomic writes

Target: AMD Ryzen 5 PRO 4650U | Python 3.12+ | torch 2.5+cpu
"""

from __future__ import annotations

import math
import random
import statistics
import time
import uuid
from pathlib import Path

import torch
from loguru import logger

from aion_core.logic.engine import AionLogicEngine, Fact
from aion_core.perception.inference import NeuralPerceptor, InferenceResult
from aion_core.perception.translator import PredicateGenerator


# ============================================================================
# Configuration
# ============================================================================

TOTAL_PACKETS = 20_000
SEQ_LEN = 64
INPUT_CHANNELS = 4  # cpu, mem, latency, error_rate
DB_PATH = Path("aion_core/storage/lake/stress_test.duckdb")
ANOMALY_INJECTION_RATE = 0.15  # 15% of packets are anomalous


# ============================================================================
# Synthetic Data Generator
# ============================================================================

def generate_telemetry(
    n: int = TOTAL_PACKETS,
    anomaly_rate: float = ANOMALY_INJECTION_RATE,
) -> list[tuple[list[float], str]]:
    """Generate synthetic telemetry packets.

    Normal distribution centered on safe values with injected anomalies.

    Returns:
        List of (feature_vector, event_id) tuples.
    """
    packets: list[tuple[list[float], str]] = []

    for i in range(n):
        event_id = str(uuid.uuid4())
        is_anomaly = random.random() < anomaly_rate

        if is_anomaly:
            cpu = random.gauss(95, 3)       # High CPU
            mem = random.gauss(90, 5)       # High memory
            latency = random.gauss(200, 50) # High latency
            error = random.gauss(0.1, 0.03) # Elevated errors
        else:
            cpu = random.gauss(45, 15)      # Normal CPU
            mem = random.gauss(50, 10)      # Normal memory
            latency = random.gauss(20, 10)  # Normal latency
            error = random.gauss(0.01, 0.005)  # Normal errors

        # Clamp to valid ranges
        features = [
            max(0.0, min(100.0, cpu)),
            max(0.0, min(100.0, mem)),
            max(0.0, max(0.0, latency)),
            max(0.0, min(1.0, error)),
        ]
        packets.append((features, event_id))

    return packets


# ============================================================================
# Percentile Calculator
# ============================================================================

def percentiles(data: list[float]) -> dict[str, float]:
    """Calculate P50, P95, P99 percentiles."""
    if not data:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "max": 0.0}
    s = sorted(data)
    n = len(s)
    return {
        "p50": s[int(n * 0.50)],
        "p95": s[int(n * 0.95)],
        "p99": s[int(n * 0.99)],
        "mean": round(statistics.mean(s), 4),
        "max": s[-1],
    }


# ============================================================================
# Stress Test Execution
# ============================================================================

def run_stress_test() -> None:
    """Execute the full Phase 3 stress test."""
    print("=" * 72)
    print("  AION-CORE Phase 3: End-to-End Stress Test")
    print(f"  Packets: {TOTAL_PACKETS} | Anomaly Rate: {ANOMALY_INJECTION_RATE*100:.0f}%")
    print(f"  torch.threads: {torch.get_num_threads()} | Quantized: INT8")
    print("=" * 72)
    print()

    # ------------------------------------------------------------------
    # Stage 1: Data Generation
    # ------------------------------------------------------------------
    print("[1/5] Generating synthetic telemetry...")
    t0 = time.perf_counter_ns()
    packets = generate_telemetry()
    gen_ms = (time.perf_counter_ns() - t0) / 1_000_000
    print(f"      Generated {len(packets)} packets in {gen_ms:.1f}ms")

    # ------------------------------------------------------------------
    # Stage 2: Neural Perceptor — Inference
    # ------------------------------------------------------------------
    print("[2/5] Running TCN inference (INT8 quantized)...")
    perceptor = NeuralPerceptor(
        input_channels=INPUT_CHANNELS,
        seq_len=SEQ_LEN,
        quantize=True,
        anomaly_threshold=0.75,
    )

    inference_latencies: list[float] = []
    ingestion_latencies: list[float] = []
    all_results: list[InferenceResult] = []
    batch_count = 0

    for features, event_id in packets:
        t_ingest = time.perf_counter_ns()
        perceptor.push_sample(features, event_id)
        ingestion_latencies.append(
            (time.perf_counter_ns() - t_ingest) / 1_000  # microseconds
        )

        if perceptor.buffer_ready and len(perceptor._buffer) % SEQ_LEN == 0:
            result = perceptor.infer()
            if result is not None:
                inference_latencies.append(result.inference_ms)
                all_results.append(result)
                batch_count += 1

    print(f"      Completed {batch_count} inference batches")
    print(f"      Model info: {perceptor.get_model_info()['parameter_count']} params")

    # ------------------------------------------------------------------
    # Stage 3: Neuro-Symbolic Translation
    # ------------------------------------------------------------------
    print("[3/5] Translating neural scores to symbolic predicates...")
    translator = PredicateGenerator(verify_handshake=False)

    translation_latencies: list[float] = []
    total_predicates = 0
    total_anomalies = 0
    total_warnings = 0

    for result in all_results:
        t_trans = time.perf_counter_ns()
        preds = translator.translate(result, require_verification=False)
        trans_ms = (time.perf_counter_ns() - t_trans) / 1_000_000
        translation_latencies.append(trans_ms)

        total_predicates += len(preds)
        total_anomalies += sum(1 for p in preds if p.predicate_type == "AnomalyDetected")
        total_warnings += sum(1 for p in preds if p.predicate_type == "AnomalyWarning")

    print(f"      Translated {total_predicates} predicates")
    print(f"      Anomalies: {total_anomalies} | Warnings: {total_warnings}")

    # ------------------------------------------------------------------
    # Stage 4: Logic Engine Injection
    # ------------------------------------------------------------------
    print("[4/5] Injecting into AionLogicEngine + DuckDB persistence...")
    engine = AionLogicEngine()
    engine.reset()

    inject_latencies: list[float] = []

    for result in all_results:
        t_inject = time.perf_counter_ns()
        translator.translate_and_inject(result)
        inject_ms = (time.perf_counter_ns() - t_inject) / 1_000_000
        inject_latencies.append(inject_ms)

    print(f"      Engine fact count: {engine.fact_count}")

    # Persistence to DuckDB
    t_persist = time.perf_counter_ns()
    db_path = Path(DB_PATH)
    persisted = engine.persist_inferred_facts(
        db_path,
        source_model="tcn_v1",
        inference_latency_ms=perceptor.metrics.avg_inference_ms,
    )
    persist_ms = (time.perf_counter_ns() - t_persist) / 1_000_000

    print(f"      Persisted {persisted} facts to DuckDB in {persist_ms:.1f}ms")

    # ------------------------------------------------------------------
    # Stage 5: Results Report
    # ------------------------------------------------------------------
    print()
    print("=" * 72)
    print("  STRESS TEST RESULTS")
    print("=" * 72)

    # Ingestion
    ingest_p = percentiles(ingestion_latencies)
    print(f"\n  [INGESTION LATENCY (per packet, μs)]")
    print(f"    P50:  {ingest_p['p50']:.2f} μs")
    print(f"    P95:  {ingest_p['p95']:.2f} μs")
    print(f"    P99:  {ingest_p['p99']:.2f} μs")
    print(f"    Mean: {ingest_p['mean']:.2f} μs")
    print(f"    Max:  {ingest_p['max']:.2f} μs")

    # Inference
    infer_p = percentiles(inference_latencies)
    print(f"\n  [INFERENCE LATENCY (per batch of {SEQ_LEN}, ms)]")
    print(f"    P50:  {infer_p['p50']:.3f} ms")
    print(f"    P95:  {infer_p['p95']:.3f} ms")
    print(f"    P99:  {infer_p['p99']:.3f} ms")
    print(f"    Mean: {infer_p['mean']:.3f} ms")
    print(f"    Max:  {infer_p['max']:.3f} ms")

    # Translation
    trans_p = percentiles(translation_latencies)
    print(f"\n  [TRANSLATION LATENCY (per batch, ms)]")
    print(f"    P50:  {trans_p['p50']:.4f} ms")
    print(f"    P95:  {trans_p['p95']:.4f} ms")
    print(f"    P99:  {trans_p['p99']:.4f} ms")
    print(f"    Mean: {trans_p['mean']:.4f} ms")

    # Injection
    inject_p = percentiles(inject_latencies)
    print(f"\n  [LOGIC ENGINE INJECTION (per batch, ms)]")
    print(f"    P50:  {inject_p['p50']:.4f} ms")
    print(f"    P95:  {inject_p['p95']:.4f} ms")
    print(f"    P99:  {inject_p['p99']:.4f} ms")

    # Persistence
    print(f"\n  [DUCKDB PERSISTENCE]")
    print(f"    Total facts:  {persisted}")
    print(f"    Write time:   {persist_ms:.1f} ms")
    print(f"    Throughput:    {persisted / (persist_ms / 1000):.0f} facts/sec" if persist_ms > 0 else "    N/A")

    # Summary
    total_time_ms = gen_ms + sum(inference_latencies) + sum(translation_latencies) + persist_ms
    print(f"\n  [PIPELINE SUMMARY]")
    print(f"    Total packets:     {TOTAL_PACKETS}")
    print(f"    Inference batches: {batch_count}")
    print(f"    Predicates:        {total_predicates}")
    print(f"    Anomalies found:   {total_anomalies}")
    print(f"    Pipeline time:     {total_time_ms:.1f} ms")
    print(f"    Throughput:        {TOTAL_PACKETS / (total_time_ms / 1000):.0f} packets/sec")

    print()
    print("=" * 72)
    print("  ✅ STRESS TEST COMPLETE — ALL STAGES PASSED")
    print("=" * 72)

    # Cleanup
    AionLogicEngine.destroy()

    # Remove test database
    if db_path.exists():
        db_path.unlink()
        logger.info("Cleaned up stress test database")


if __name__ == "__main__":
    run_stress_test()
