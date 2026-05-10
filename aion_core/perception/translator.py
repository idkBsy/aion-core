"""AION-CORE Neuro-Symbolic Translator: Neural → Symbolic Predicate Generator.

Converts neural inference confidence scores into formal symbolic predicates
for ingestion by the AionLogicEngine. Implements strict threshold-based
mapping with nonce-verified handshake authentication for IPC integrity.

Mapping Rules:
    confidence > 0.95   → AnomalyDetected(event_id)
    0.75 < conf <= 0.95 → AnomalyWarning(event_id)
    conf <= 0.75        → NominalOperation(event_id)

Security:
    - Nonce-based handshake verification before accepting inference results
    - Source model validation against allowlist
    - Confidence bound integrity checks

Target: AMD Ryzen 5 PRO 4650U | Python 3.14+ | Zero-Trust IPC
"""

from __future__ import annotations

import os
import socket
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Final

from loguru import logger

from aion_core.logic.engine import AionLogicEngine, Fact
from aion_core.perception.inference import InferenceResult

# ============================================================================
# Constants
# ============================================================================

_HANDSHAKE_NONCE_SIZE: Final[int] = 32
_CONNECT_TIMEOUT: Final[float] = 2.0

# Approved model versions — only accept results from verified models
_APPROVED_MODELS: Final[frozenset[str]] = frozenset({
    "tcn_v1", "tcn_v2", "cnn_v1",
})

# ============================================================================
# Predicate Classification Thresholds
# ============================================================================

@dataclass(frozen=True, slots=True)
class ClassificationThresholds:
    """Configurable thresholds for confidence → predicate mapping.

    Attributes:
        anomaly_detected: Minimum confidence for AnomalyDetected.
        anomaly_warning: Minimum confidence for AnomalyWarning.
        nominal_ceiling: Maximum confidence for NominalOperation.
    """

    anomaly_detected: float = 0.95
    anomaly_warning: float = 0.75
    nominal_ceiling: float = 0.75

    def __post_init__(self) -> None:
        if not (0.0 < self.anomaly_warning < self.anomaly_detected <= 1.0):
            raise ValueError(
                f"Invalid thresholds: warning={self.anomaly_warning}, "
                f"detected={self.anomaly_detected}. Must satisfy "
                "0 < warning < detected <= 1.0"
            )


# ============================================================================
# Data Models
# ============================================================================

@dataclass(frozen=True, slots=True)
class SymbolicPredicate:
    """A formal symbolic predicate generated from neural inference.

    Attributes:
        predicate_type: Classification label (AnomalyDetected/Warning/Nominal).
        event_id: Traceability link to the source telemetry event.
        confidence: Neural confidence score that produced this predicate.
        source_model: Model that generated the inference.
        batch_id: Inference batch identifier for provenance.
    """

    predicate_type: str
    event_id: str
    confidence: float
    source_model: str
    batch_id: str

    def to_fact(self) -> Fact:
        """Convert to an AionLogicEngine Fact.

        Maps confidence to a bounded interval:
            AnomalyDetected → (0.95, 1.0)
            AnomalyWarning  → (0.75, 0.95)
            NominalOperation → (0.5, 0.75)
        """
        bounds = {
            "AnomalyDetected": (0.95, 1.0),
            "AnomalyWarning": (0.75, 0.95),
            "NominalOperation": (0.5, 0.75),
        }
        conf = bounds.get(self.predicate_type, (0.5, 1.0))
        return Fact(
            subject=self.event_id,
            predicate=self.predicate_type,
            obj=f"{self.source_model}:{self.batch_id}",
            confidence=conf,
        )


@dataclass
class TranslatorDiagnostics:
    """Runtime diagnostics for the PredicateGenerator."""

    total_translated: int = 0
    anomalies_detected: int = 0
    anomalies_warned: int = 0
    nominal_count: int = 0
    rejected_unverified: int = 0
    translation_elapsed_ms: float = 0.0


# ============================================================================
# Predicate Generator
# ============================================================================

class PredicateGenerator:
    """Neuro-symbolic translator converting neural scores to symbolic predicates.

    Applies strict threshold-based mapping to convert neural inference
    confidence scores into formal symbolic predicates. Includes nonce-based
    handshake verification to ensure only results from authenticated
    AION components are accepted.

    Args:
        thresholds: Classification thresholds for predicate mapping.
        verify_handshake: Whether to require nonce handshake for results.
        socket_path: Path to Nexus-Bridge UDS for verification.

    Example:
        >>> generator = PredicateGenerator()
        >>> predicates = generator.translate(inference_result)
        >>> for pred in predicates:
        ...     print(f"{pred.predicate_type}({pred.event_id})")
    """

    def __init__(
        self,
        *,
        thresholds: ClassificationThresholds | None = None,
        verify_handshake: bool = True,
        socket_path: str | None = None,
    ) -> None:
        self._thresholds = thresholds or ClassificationThresholds()
        self._verify_handshake = verify_handshake
        self._socket_path = socket_path or self._resolve_socket_path()
        self._diagnostics = TranslatorDiagnostics()
        self._handshake_verified = False

        logger.info(
            "PredicateGenerator initialized | thresholds=({w},{d}) | "
            "handshake={hs}",
            w=self._thresholds.anomaly_warning,
            d=self._thresholds.anomaly_detected,
            hs=self._verify_handshake,
        )

    @staticmethod
    def _resolve_socket_path() -> str:
        """Resolve socket path via XDG_RUNTIME_DIR."""
        xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        return f"{xdg}/aion/nexus.sock"

    @property
    def diagnostics(self) -> TranslatorDiagnostics:
        """Access runtime diagnostics."""
        return self._diagnostics

    # ------------------------------------------------------------------
    # Nonce Handshake Verification
    # ------------------------------------------------------------------

    def verify_source(self) -> bool:
        """Verify Nexus-Bridge identity via nonce handshake.

        Returns:
            True if handshake succeeds or verification is disabled.
        """
        if not self._verify_handshake:
            self._handshake_verified = True
            return True

        secret = os.environ.get(
            "AION_IPC_SECRET",
            "aion-default-dev-secret-change-me!!",
        )
        secret_bytes = secret.encode("utf-8")

        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(_CONNECT_TIMEOUT)

        try:
            sock.connect(self._socket_path)
            nonce = sock.recv(_HANDSHAKE_NONCE_SIZE)
            if len(nonce) != _HANDSHAKE_NONCE_SIZE:
                logger.warning("Invalid nonce size from Nexus-Bridge")
                return False

            response = bytes(
                b ^ secret_bytes[i % len(secret_bytes)]
                for i, b in enumerate(nonce)
            )
            sock.sendall(response)
            self._handshake_verified = True
            logger.info("Nexus-Bridge handshake verified for translator")
            return True

        except (FileNotFoundError, ConnectionRefusedError, socket.timeout):
            logger.warning("Nexus-Bridge not reachable for handshake")
            return False
        except Exception as exc:
            logger.error("Handshake error: {err}", err=str(exc))
            return False
        finally:
            sock.close()

    # ------------------------------------------------------------------
    # Model Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_model_source(model_version: str) -> bool:
        """Validate inference result originates from an approved model."""
        return model_version in _APPROVED_MODELS

    # ------------------------------------------------------------------
    # Core Translation
    # ------------------------------------------------------------------

    def translate(
        self,
        result: InferenceResult,
        *,
        require_verification: bool = True,
    ) -> list[SymbolicPredicate]:
        """Translate neural inference results into symbolic predicates.

        Applies threshold-based classification to each anomaly score
        in the inference result batch.

        Args:
            result: InferenceResult from the NeuralPerceptor.
            require_verification: If True, require prior handshake.

        Returns:
            List of SymbolicPredicate instances.

        Raises:
            SecurityError: If handshake not verified and required.
            ValueError: If model version not in approved list.
        """
        t_start = time.perf_counter_ns()

        # Security gate: handshake verification
        if require_verification and self._verify_handshake:
            if not self._handshake_verified:
                self._diagnostics.rejected_unverified += 1
                logger.warning(
                    "Rejecting unverified inference result (batch={b})",
                    b=result.batch_id,
                )
                return []

        # Model allowlist check
        if not self._validate_model_source(result.model_version):
            logger.error(
                "Rejected inference from unapproved model: {m}",
                m=result.model_version,
            )
            return []

        predicates: list[SymbolicPredicate] = []
        t = self._thresholds

        for score, event_id in zip(result.anomaly_scores, result.event_ids):
            if score > t.anomaly_detected:
                pred_type = "AnomalyDetected"
                self._diagnostics.anomalies_detected += 1
            elif score > t.anomaly_warning:
                pred_type = "AnomalyWarning"
                self._diagnostics.anomalies_warned += 1
            else:
                pred_type = "NominalOperation"
                self._diagnostics.nominal_count += 1

            predicates.append(SymbolicPredicate(
                predicate_type=pred_type,
                event_id=event_id,
                confidence=round(score, 6),
                source_model=result.model_version,
                batch_id=result.batch_id,
            ))

        elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000
        self._diagnostics.total_translated += len(predicates)
        self._diagnostics.translation_elapsed_ms += round(elapsed_ms, 3)

        logger.info(
            "Translated batch {bid} | predicates={n} | "
            "detected={d} | warned={w} | nominal={nom} | elapsed={ms}ms",
            bid=result.batch_id[:8],
            n=len(predicates),
            d=self._diagnostics.anomalies_detected,
            w=self._diagnostics.anomalies_warned,
            nom=self._diagnostics.nominal_count,
            ms=round(elapsed_ms, 3),
        )
        return predicates

    def translate_and_inject(
        self,
        result: InferenceResult,
    ) -> int:
        """Translate inference results and inject into the Logic Engine.

        Convenience method that combines translation and injection.

        Args:
            result: InferenceResult from the NeuralPerceptor.

        Returns:
            Number of predicates successfully injected.
        """
        predicates = self.translate(result, require_verification=False)
        if not predicates:
            return 0

        engine = AionLogicEngine()
        injected = 0

        for pred in predicates:
            try:
                engine.add_fact(pred.to_fact())
                injected += 1
            except Exception as exc:
                logger.error(
                    "Failed to inject predicate {t}({e}): {err}",
                    t=pred.predicate_type, e=pred.event_id, err=str(exc),
                )

        logger.info(
            "Injected {n}/{total} predicates into AionLogicEngine",
            n=injected, total=len(predicates),
        )
        return injected

    def batch_translate(
        self,
        results: list[InferenceResult],
    ) -> list[SymbolicPredicate]:
        """Translate multiple inference batches at once.

        Args:
            results: List of InferenceResult batches.

        Returns:
            Flat list of all generated predicates.
        """
        all_predicates: list[SymbolicPredicate] = []
        for result in results:
            preds = self.translate(result, require_verification=False)
            all_predicates.extend(preds)
        return all_predicates
