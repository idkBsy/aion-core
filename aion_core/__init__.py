"""AION-CORE: Industrial-Grade Neuro-Symbolic Inference Framework.

Designed from the ground up for edge-class hardware — specifically the
AMD Ryzen 5 PRO 4650U (Zen 2, 6C/12T). Every thread budget, memory
ceiling, and kernel interaction in this framework assumes a resource-
constrained deployment where GPU offload is unavailable.

The threading defaults below pin compute-bound workloads to the 6
physical cores to avoid SMT contention on Zen 2's shared FP pipelines.
Inter-op parallelism is capped at 2 threads to leave headroom for the
Rust Nexus-Bridge and DuckDB writer tasks.
"""

__version__ = "1.0.0-beta"
__author__ = "AION Engineering"

import os

# ---------------------------------------------------------------------------
# Zen 2 Threading Strategy
# SMT on Ryzen PRO shares the FP/SIMD execution units between logical
# cores. For inference workloads dominated by FP32/INT8 ops, pinning to
# physical cores eliminates the ~15-20% throughput penalty from SMT
# resource contention observed in torch benchmarks.
# ---------------------------------------------------------------------------
_PHYSICAL_CORES: int = 6

os.environ.setdefault("OMP_NUM_THREADS", str(_PHYSICAL_CORES))
os.environ.setdefault("MKL_NUM_THREADS", str(_PHYSICAL_CORES))
os.environ.setdefault("OPENBLAS_NUM_THREADS", str(_PHYSICAL_CORES))

try:
    import torch
    torch.set_num_threads(_PHYSICAL_CORES)
    torch.set_num_interop_threads(2)
except ImportError:
    pass
