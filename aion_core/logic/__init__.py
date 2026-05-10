"""AION-Logica: Symbolic Reasoning Engine Module.

Exposes the core reasoning engine and data types for neuro-symbolic
integration with the AION-CORE framework.
"""

from aion_core.logic.engine import (
    AionLogicEngine,
    Fact,
    FactSource,
    ReasoningResult,
    ReasoningStatus,
    validate_fol_consistency,
)

__all__ = [
    "AionLogicEngine",
    "Fact",
    "FactSource",
    "ReasoningResult",
    "ReasoningStatus",
    "validate_fol_consistency",
]
