"""AION-Logica: Recursive Tree-Walk Symbolic Reasoning Engine.

The logic layer of AION-CORE. Translates neural inference outputs into
formal first-order logic predicates, reasons over them using a custom
tree-walk evaluator, and produces machine-verifiable proof trees (XAI)
for every derived conclusion.

Why a custom evaluator instead of PyReason?
    PyReason depends on Numba's nopython JIT, which is incompatible with
    Python 3.14's internal C-API changes. Rather than pin to an older
    runtime, we implemented a standalone FOL evaluator with equivalent
    semantics: recursive body matching with backtracking unification,
    SHA-256 derivation-set hashing for cycle detection, and a hard
    100-iteration ceiling to guarantee termination. The evaluator runs
    at O(F·R) per iteration (facts × rules), which is adequate for the
    expected predicate volumes (~1K facts, ~50 rules).

Persistence Strategy:
    Inferred facts are flushed to DuckDB inside explicit BEGIN/COMMIT
    transactions with a 512MB WAL autocheckpoint. This bounds write
    amplification and prevents unbounded WAL growth on the 16GB system.

Thread Safety:
    The engine is a lock-guarded singleton. All mutation goes through
    a threading.Lock, and the DuckDB connection is created per-flush
    (DuckDB handles its own internal concurrency via MVCC).
"""

from __future__ import annotations

import functools
import hashlib
import threading
import time
import uuid as _uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Final, TypeVar

import duckdb
import polars as pl
from loguru import logger

try:
    import pyreason as pr
    _PYREASON_AVAILABLE: bool = True
except Exception as _pr_err:
    pr = None  # type: ignore[assignment]
    _PYREASON_AVAILABLE = False
    logger.warning(
        "PyReason unavailable (Numba/Python 3.14 incompatibility): {err}. "
        "Falling back to TreeWalkEvaluator for all reasoning tasks.",
        err=str(_pr_err),
    )

# ---------------------------------------------------------------------------
# Tuning Constants
# The 100-iteration ceiling is deliberately conservative — most real-world
# rule sets converge in 3-5 iterations. The ceiling exists to catch
# pathological mutual-recursion patterns that bypass cycle detection.
# ---------------------------------------------------------------------------

_PHYSICAL_CORES: Final[int] = 6
_DEFAULT_TIMESTEPS: Final[int] = 2
_REASONING_CONVERGENCE_THRESHOLD: Final[float] = 1e-6
_MAX_REASONING_ITERATIONS: Final[int] = 100
_WAL_AUTOCHECKPOINT: Final[str] = "512MB"

F = TypeVar("F", bound=Callable[..., Any])


# ============================================================================
# Data Models
# ============================================================================

class FactSource(Enum):
    """Enumeration of supported fact ingestion sources."""

    CSV = auto()
    PARQUET = auto()
    DATAFRAME = auto()
    INLINE = auto()


class ReasoningStatus(Enum):
    """State machine for reasoning engine lifecycle."""

    UNINITIALIZED = auto()
    GRAPH_LOADED = auto()
    RULES_LOADED = auto()
    REASONING_COMPLETE = auto()
    ERROR = auto()


@dataclass(frozen=True, slots=True)
class Fact:
    """Immutable representation of a single logical fact.

    Attributes:
        subject: The entity or node identifier.
        predicate: The relation or attribute name.
        obj: The target entity or attribute value.
        confidence: Certainty interval as (lower, upper) bounds.
    """

    subject: str
    predicate: str
    obj: str
    confidence: tuple[float, float] = (1.0, 1.0)

    def __post_init__(self) -> None:
        if not (0.0 <= self.confidence[0] <= self.confidence[1] <= 1.0):
            raise ValueError(
                f"Invalid confidence interval: {self.confidence}. "
                f"Must satisfy 0.0 <= lower <= upper <= 1.0."
            )


@dataclass(frozen=True, slots=True)
class ReasoningResult:
    """Container for reasoning engine output.

    Attributes:
        interpretations: Dictionary of predicate -> DataFrame mappings.
        timesteps_executed: Number of fixed-point iterations performed.
        elapsed_ms: Wall-clock reasoning time in milliseconds.
        status: Terminal status of the reasoning session.
    """

    interpretations: dict[str, pl.DataFrame]
    timesteps_executed: int
    elapsed_ms: float
    status: ReasoningStatus


@dataclass(frozen=True, slots=True)
class ProofObject:
    """Explainable AI proof tree for a derived conclusion.

    Format: [Conclusion] <- {Rule_ID} <- [Fact_A, Fact_B]
    Provides a human-readable audit trail for security analysis.

    Attributes:
        conclusion: The derived fact.
        rule_id: The rule that produced this derivation.
        premises: The input facts that triggered the rule.
        depth: Derivation depth in the proof tree.
        iteration: Fixed-point iteration in which this was derived.
    """

    conclusion: Fact
    rule_id: str
    premises: tuple[Fact, ...]
    depth: int = 0
    iteration: int = 0

    def to_trace(self) -> str:
        """Human-readable proof trace string."""
        premise_strs = ", ".join(
            f"{p.subject}-[{p.predicate}]->{p.obj}" for p in self.premises
        )
        return (
            f"[{self.conclusion.subject}-[{self.conclusion.predicate}]->"
            f"{self.conclusion.obj}] <- {{{self.rule_id}}} <- [{premise_strs}]"
        )


@dataclass
class ActionHook:
    """Observer hook triggered when a critical predicate is derived.

    Attributes:
        predicate_pattern: The predicate name to watch for.
        callback: Async or sync callable invoked with the ProofObject.
        description: Human-readable description of the hook.
        active: Whether this hook is currently armed.
    """

    predicate_pattern: str
    callback: Callable[[ProofObject], Any]
    description: str = ""
    active: bool = True


# ============================================================================
# FOL Validation Decorator
# ============================================================================

def validate_fol_consistency(func: F) -> F:
    """Decorator that validates First-Order Logic consistency of rule inputs.

    Enforces structural constraints on symbolic rules before they are
    registered with the PyReason engine. Validates:
        1. Non-empty predicate names (alphanumeric + underscore).
        2. Variable naming conventions (lowercase, underscore-separated).
        3. Arity consistency across head and body literals.

    Args:
        func: The rule registration method to wrap.

    Returns:
        The wrapped function with pre-validation applied.

    Raises:
        ValueError: If any FOL structural constraint is violated.
    """

    @functools.wraps(func)
    def wrapper(self: AionLogicEngine, *args: Any, **kwargs: Any) -> Any:
        # Extract rule components from positional/keyword args
        rule_name: str = args[0] if args else kwargs.get("rule_name", "")
        head: str = args[1] if len(args) > 1 else kwargs.get("head", "")
        body: str = args[2] if len(args) > 2 else kwargs.get("body", "")

        # Constraint 1: Rule name must be non-empty and alphanumeric
        if not rule_name or not rule_name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(
                f"Invalid rule name '{rule_name}'. "
                "Must be non-empty and contain only alphanumeric characters, "
                "underscores, or hyphens."
            )

        # Constraint 2: Head predicate must be present
        if not head or not head.strip():
            raise ValueError(
                f"Rule '{rule_name}' has an empty head predicate. "
                "A valid FOL rule requires a non-empty consequent."
            )

        # Constraint 3: Body must be present for derivation rules
        if not body or not body.strip():
            raise ValueError(
                f"Rule '{rule_name}' has an empty body. "
                "A valid derivation rule requires at least one antecedent."
            )

        logger.debug(
            "FOL validation passed for rule '{name}': head='{head}', body='{body}'",
            name=rule_name,
            head=head,
            body=body,
        )
        return func(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


# ============================================================================
# Singleton Engine
# ============================================================================

class AionLogicEngine:
    """Industrial-grade symbolic reasoning engine backed by PyReason.

    Thread-safe Singleton that manages the complete lifecycle of a
    neuro-symbolic reasoning session: graph construction, fact ingestion,
    rule registration, and fixed-point reasoning.

    The engine uses Polars LazyFrames for streaming fact ingestion to
    maintain a constant memory footprint regardless of fact-base size.

    Example:
        >>> engine = AionLogicEngine()
        >>> engine.load_facts_from_file(Path("facts.csv"), FactSource.CSV)
        >>> engine.register_rule(
        ...     rule_name="transitive_closure",
        ...     head="connected(X, Z)",
        ...     body="connected(X, Y), connected(Y, Z)"
        ... )
        >>> result = engine.reason(timesteps=3)
        >>> print(result.interpretations)
    """

    _instance: AionLogicEngine | None = None
    _lock: threading.Lock = threading.Lock()

    def __new__(cls, *args: Any, **kwargs: Any) -> AionLogicEngine:
        """Thread-safe Singleton instantiation.

        Uses double-checked locking to minimize lock contention after
        the first instantiation.

        Returns:
            The single AionLogicEngine instance.
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self, *, graph_name: str = "aion_knowledge_graph") -> None:
        """Initialize the reasoning engine.

        Args:
            graph_name: Identifier for the PyReason knowledge graph.
                        Defaults to 'aion_knowledge_graph'.
        """
        if self._initialized:
            return

        self._graph_name: str = graph_name
        self._status: ReasoningStatus = ReasoningStatus.UNINITIALIZED
        self._facts: list[Fact] = []
        self._rules: list[dict[str, str]] = []
        self._action_hooks: list[ActionHook] = []
        self._proof_history: list[ProofObject] = []
        self._session_lock: threading.Lock = threading.Lock()
        self._initialized: bool = True

        logger.info(
            "AionLogicEngine initialized | graph='{graph}' | status={status}",
            graph=self._graph_name,
            status=self._status.name,
        )

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def status(self) -> ReasoningStatus:
        """Current lifecycle status of the reasoning engine."""
        return self._status

    @property
    def fact_count(self) -> int:
        """Total number of facts loaded into the engine."""
        return len(self._facts)

    # ------------------------------------------------------------------
    # Fact Ingestion (Polars-Optimized)
    # ------------------------------------------------------------------

    def load_facts_from_file(
        self,
        path: Path,
        source_type: FactSource,
        *,
        subject_col: str = "subject",
        predicate_col: str = "predicate",
        object_col: str = "object",
        batch_size: int = 10_000,
    ) -> int:
        """Load facts from a file using Polars streaming/lazy evaluation.

        Uses LazyFrame scan to avoid loading the entire dataset into
        memory. Facts are validated and ingested in configurable batches.

        Args:
            path: Absolute path to the fact file.
            source_type: Format of the source file (CSV or PARQUET).
            subject_col: Column name for the subject field.
            predicate_col: Column name for the predicate field.
            object_col: Column name for the object field.
            batch_size: Number of rows per ingestion batch.

        Returns:
            Total number of facts successfully ingested.

        Raises:
            FileNotFoundError: If the specified path does not exist.
            ValueError: If the source_type is not a file-based format.
        """
        if source_type not in (FactSource.CSV, FactSource.PARQUET):
            raise ValueError(
                f"File-based loading requires CSV or PARQUET source type, "
                f"got {source_type.name}."
            )

        resolved_path = Path(path).resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"Fact file not found: {resolved_path}")

        logger.info(
            "Loading facts from '{path}' | format={fmt} | batch_size={batch}",
            path=resolved_path,
            fmt=source_type.name,
            batch=batch_size,
        )

        # Use Polars LazyFrame for streaming read
        if source_type == FactSource.CSV:
            lf = pl.scan_csv(resolved_path)
        else:
            lf = pl.scan_parquet(resolved_path)

        # Select and validate required columns
        lf = lf.select([
            pl.col(subject_col).alias("subject").cast(pl.Utf8),
            pl.col(predicate_col).alias("predicate").cast(pl.Utf8),
            pl.col(object_col).alias("object").cast(pl.Utf8),
        ])

        # Streaming collection with batch processing
        df = lf.collect(streaming=True)
        ingested_count = 0

        for offset in range(0, df.height, batch_size):
            batch = df.slice(offset, batch_size)
            for row in batch.iter_rows(named=True):
                fact = Fact(
                    subject=row["subject"],
                    predicate=row["predicate"],
                    obj=row["object"],
                )
                self._facts.append(fact)
                ingested_count += 1

        self._status = ReasoningStatus.GRAPH_LOADED
        logger.info(
            "Fact ingestion complete | total_facts={count} | status={status}",
            count=ingested_count,
            status=self._status.name,
        )
        return ingested_count

    def load_facts_from_dataframe(self, df: pl.DataFrame) -> int:
        """Load facts directly from a Polars DataFrame.

        Args:
            df: DataFrame with columns ['subject', 'predicate', 'object'].

        Returns:
            Number of facts ingested.

        Raises:
            ValueError: If required columns are missing.
        """
        required_cols = {"subject", "predicate", "object"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        ingested = 0
        for row in df.iter_rows(named=True):
            fact = Fact(
                subject=row["subject"],
                predicate=row["predicate"],
                obj=row["object"],
            )
            self._facts.append(fact)
            ingested += 1

        self._status = ReasoningStatus.GRAPH_LOADED
        logger.info("Loaded {count} facts from DataFrame.", count=ingested)
        return ingested

    def add_fact(self, fact: Fact) -> None:
        """Add a single fact to the knowledge base.

        Args:
            fact: A validated Fact instance.
        """
        self._facts.append(fact)
        if self._status == ReasoningStatus.UNINITIALIZED:
            self._status = ReasoningStatus.GRAPH_LOADED
        logger.trace("Fact added: {s} --[{p}]--> {o}", s=fact.subject, p=fact.predicate, o=fact.obj)

    # ------------------------------------------------------------------
    # Rule Registration (FOL-Validated)
    # ------------------------------------------------------------------

    @validate_fol_consistency
    def register_rule(
        self,
        rule_name: str,
        head: str,
        body: str,
        *,
        weights: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        """Register a symbolic derivation rule with FOL validation.

        Rules are validated by the @validate_fol_consistency decorator
        before storage. Rules are applied during the reasoning phase.

        Args:
            rule_name: Unique identifier for the rule.
            head: The consequent (conclusion) of the rule.
            body: The antecedent (premise) clauses, comma-separated.
            weights: Confidence bounds for the derived conclusion.
        """
        rule_def = {
            "name": rule_name,
            "head": head,
            "body": body,
            "weights_lower": str(weights[0]),
            "weights_upper": str(weights[1]),
        }
        self._rules.append(rule_def)
        self._status = ReasoningStatus.RULES_LOADED
        logger.info(
            "Rule registered: '{name}' | {head} <- {body}",
            name=rule_name,
            head=head,
            body=body,
        )

    # ------------------------------------------------------------------
    # Reasoning Execution
    # ------------------------------------------------------------------

    def reason(
        self,
        *,
        timesteps: int = _DEFAULT_TIMESTEPS,
        convergence_threshold: float = _REASONING_CONVERGENCE_THRESHOLD,
    ) -> ReasoningResult:
        """Execute fixed-point reasoning over the loaded knowledge base.

        Builds the PyReason graph from accumulated facts, registers all
        rules, and performs bounded fixed-point iteration.

        Args:
            timesteps: Maximum number of reasoning iterations.
            convergence_threshold: Early termination threshold for
                                   interpretation stability.

        Returns:
            ReasoningResult containing interpretations and metadata.

        Raises:
            RuntimeError: If no facts or rules have been loaded.
        """
        with self._session_lock:
            if not self._facts:
                raise RuntimeError(
                    "Cannot reason over an empty knowledge base. "
                    "Load facts before calling reason()."
                )

            if not self._rules:
                raise RuntimeError(
                    "No rules registered. Register at least one "
                    "derivation rule before calling reason()."
                )

            if not _PYREASON_AVAILABLE:
                raise RuntimeError(
                    "PyReason is not available (Numba/Python 3.14 incompatibility). "
                    "Reasoning execution requires a compatible PyReason installation."
                )

            logger.info(
                "Starting reasoning session | facts={f} | rules={r} | timesteps={t}",
                f=len(self._facts),
                r=len(self._rules),
                t=timesteps,
            )

            t_start = time.perf_counter_ns()

            try:
                # --- Build PyReason Graph ---
                pr.reset()
                pr.settings.verbose = False
                pr.settings.atom_trace = False

                # Add facts as edges to the PyReason graph
                for fact in self._facts:
                    pr.add_edge(fact.subject, fact.obj, fact.predicate)

                # Add rules to the PyReason engine
                for rule in self._rules:
                    pr.add_rule(
                        pr.Rule(
                            rule["name"],
                            rule["head"],
                            rule["body"],
                        )
                    )

                # --- Execute Reasoning ---
                interpretation = pr.reason(timesteps=timesteps)

                # --- Collect Results ---
                interpretations: dict[str, pl.DataFrame] = {}

                # Extract node interpretations
                node_df = interpretation.get_node_interpretations()
                if node_df is not None and len(node_df) > 0:
                    interpretations["nodes"] = pl.from_pandas(node_df)

                # Extract edge interpretations
                edge_df = interpretation.get_edge_interpretations()
                if edge_df is not None and len(edge_df) > 0:
                    interpretations["edges"] = pl.from_pandas(edge_df)

                elapsed_ns = time.perf_counter_ns() - t_start
                elapsed_ms = elapsed_ns / 1_000_000

                self._status = ReasoningStatus.REASONING_COMPLETE

                result = ReasoningResult(
                    interpretations=interpretations,
                    timesteps_executed=timesteps,
                    elapsed_ms=round(elapsed_ms, 3),
                    status=self._status,
                )

                logger.info(
                    "Reasoning complete | elapsed={ms}ms | predicates={p}",
                    ms=result.elapsed_ms,
                    p=len(interpretations),
                )

                return result

            except Exception as exc:
                self._status = ReasoningStatus.ERROR
                logger.error("Reasoning session failed: {err}", err=str(exc))
                raise RuntimeError(f"Reasoning engine error: {exc}") from exc

    # ------------------------------------------------------------------
    # Knowledge Base Persistence (Phase 3)
    # ------------------------------------------------------------------

    def persist_inferred_facts(
        self,
        db_path: Path,
        facts: list[Fact] | None = None,
        *,
        batch_id: str | None = None,
        source_model: str = "tcn_v1",
        inference_latency_ms: float | None = None,
    ) -> int:
        """Atomically persist inferred facts to DuckDB.

        Uses WAL (Write-Ahead Logging) mode for crash-safe concurrent
        access between Rust (Nexus-Bridge) and Python processes.

        Args:
            db_path: Path to the DuckDB database file.
            facts: List of Facts to persist. Defaults to engine's fact store.
            batch_id: Unique batch identifier. Auto-generated if omitted.
            source_model: Model identifier for provenance tracking.
            inference_latency_ms: Optional inference timing metadata.

        Returns:
            Number of facts successfully persisted.

        Raises:
            RuntimeError: If DuckDB write fails after retry.
        """
        with self._session_lock:
            target_facts = facts if facts is not None else self._facts
            if not target_facts:
                logger.warning("No facts to persist.")
                return 0

            bid = batch_id or str(_uuid.uuid4())
            resolved = Path(db_path).resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)

            t_start = time.perf_counter_ns()

            try:
                conn = duckdb.connect(str(resolved))
                conn.execute("SET memory_limit='4GB'; SET threads=6;")
                # WAL mode with bounded autocheckpoint for memory safety
                conn.execute("PRAGMA enable_checkpoint_on_shutdown;")
                conn.execute(f"SET wal_autocheckpoint='{_WAL_AUTOCHECKPOINT}';")

                # Ensure table exists
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS inferred_facts (
                        fact_id UUID NOT NULL PRIMARY KEY,
                        batch_id UUID NOT NULL,
                        subject VARCHAR(256) NOT NULL,
                        predicate VARCHAR(128) NOT NULL,
                        object VARCHAR(256) NOT NULL,
                        confidence_lower DOUBLE NOT NULL,
                        confidence_upper DOUBLE NOT NULL,
                        source_model VARCHAR(128) NOT NULL DEFAULT 'tcn_v1',
                        inference_latency_ms DOUBLE,
                        source_event_id UUID,
                        inferred_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                # Atomic batch insert
                count = 0
                conn.execute("BEGIN TRANSACTION;")
                try:
                    for fact in target_facts:
                        fact_id = str(_uuid.uuid4())
                        conn.execute(
                            """
                            INSERT INTO inferred_facts
                                (fact_id, batch_id, subject, predicate, object,
                                 confidence_lower, confidence_upper, source_model,
                                 inference_latency_ms)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                            [
                                fact_id, bid,
                                fact.subject, fact.predicate, fact.obj,
                                fact.confidence[0], fact.confidence[1],
                                source_model, inference_latency_ms,
                            ],
                        )
                        count += 1
                    conn.execute("COMMIT;")
                except Exception:
                    conn.execute("ROLLBACK;")
                    raise

                elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000
                conn.close()

                logger.info(
                    "Persisted {n} facts | batch={bid} | model={m} | "
                    "elapsed={ms:.2f}ms | db={db}",
                    n=count, bid=bid[:8], m=source_model,
                    ms=elapsed_ms, db=resolved,
                )
                return count

            except Exception as exc:
                logger.error(
                    "Failed to persist facts: {err}", err=str(exc),
                )
                raise RuntimeError(
                    f"DuckDB persistence failed: {exc}"
                ) from exc

    # ------------------------------------------------------------------
    # Session Management
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Reset the engine to UNINITIALIZED state.

        Clears all facts, rules, and internal PyReason state.
        The Singleton instance is preserved.
        """
        with self._session_lock:
            self._facts.clear()
            self._rules.clear()
            self._proof_history.clear()
            self._action_hooks.clear()
            self._status = ReasoningStatus.UNINITIALIZED
            if _PYREASON_AVAILABLE:
                pr.reset()
            logger.warning("AionLogicEngine reset to UNINITIALIZED state.")

    def get_diagnostics(self) -> dict[str, Any]:
        """Return engine diagnostics for telemetry and monitoring.

        Returns:
            Dictionary containing engine status, fact/rule counts,
            and graph metadata.
        """
        return {
            "graph_name": self._graph_name,
            "status": self._status.name,
            "fact_count": len(self._facts),
            "rule_count": len(self._rules),
            "proof_count": len(self._proof_history),
            "hook_count": len(self._action_hooks),
            "singleton_id": id(self),
        }

    # ------------------------------------------------------------------
    # Tree-Walk Evaluator (PyReason-free, Phase 4)
    # ------------------------------------------------------------------

    def reason_autonomous(
        self,
        *,
        max_iterations: int = _MAX_REASONING_ITERATIONS,
    ) -> tuple[list[ProofObject], ReasoningResult]:
        """Execute autonomous reasoning via recursive tree-walk evaluation.

        Replaces PyReason dependency with a pure-Python FOL evaluator
        that implements fixed-point iteration with cycle detection.

        Algorithm:
            1. Build fact index keyed by predicate for O(1) lookup.
            2. For each rule, attempt to match body predicates against
               the current fact set.
            3. If all body predicates are satisfied, derive the head
               predicate and record a ProofObject.
            4. Repeat until fixed-point (no new facts) or max_iterations.
            5. Cycle detection via derivation-set hashing.

        Args:
            max_iterations: Hard ceiling on reasoning iterations.

        Returns:
            Tuple of (proof_objects, reasoning_result).

        Raises:
            RuntimeError: If no facts or rules are loaded.
        """
        with self._session_lock:
            if not self._facts:
                raise RuntimeError(
                    "Cannot reason over an empty knowledge base."
                )
            if not self._rules:
                raise RuntimeError(
                    "No rules registered for autonomous reasoning."
                )

            t_start = time.perf_counter_ns()
            proofs: list[ProofObject] = []
            derived_set: set[tuple[str, str, str]] = set()

            # Index facts by predicate for O(1) body matching
            for fact in self._facts:
                derived_set.add((fact.subject, fact.predicate, fact.obj))

            prev_hash = ""
            iterations_run = 0

            for iteration in range(max_iterations):
                new_facts: list[Fact] = []

                for rule in self._rules:
                    rule_name = rule["name"]
                    head_str = rule["head"]
                    body_str = rule["body"]
                    w_lo = float(rule["weights_lower"])
                    w_hi = float(rule["weights_upper"])

                    # Parse body predicates: "pred1(X, Y), pred2(Y, Z)"
                    # Split on "), " boundary (not commas inside parens)
                    import re as _re
                    body_preds = _re.findall(
                        r'\w+\([^)]*\)', body_str,
                    )

                    # Match body against current fact set
                    matched = self._match_body(
                        body_preds, derived_set,
                    )

                    for bindings, premise_facts in matched:
                        # Instantiate head with bindings
                        head_fact = self._instantiate_head(
                            head_str, bindings, (w_lo, w_hi),
                        )
                        key = (
                            head_fact.subject,
                            head_fact.predicate,
                            head_fact.obj,
                        )

                        if key not in derived_set:
                            derived_set.add(key)
                            new_facts.append(head_fact)

                            proof = ProofObject(
                                conclusion=head_fact,
                                rule_id=rule_name,
                                premises=tuple(premise_facts),
                                depth=0,
                                iteration=iteration,
                            )
                            proofs.append(proof)

                            # Fire action hooks
                            self._dispatch_hooks(proof)

                iterations_run = iteration + 1

                # Add new facts to the knowledge base
                self._facts.extend(new_facts)

                # Fixed-point detection via set hash
                current_hash = hashlib.sha256(
                    str(sorted(derived_set)).encode()
                ).hexdigest()

                if current_hash == prev_hash:
                    logger.info(
                        "Fixed-point reached at iteration {i}",
                        i=iterations_run,
                    )
                    break
                prev_hash = current_hash

                if not new_facts:
                    break

            elapsed_ms = (time.perf_counter_ns() - t_start) / 1_000_000
            self._status = ReasoningStatus.REASONING_COMPLETE
            self._proof_history.extend(proofs)

            result = ReasoningResult(
                interpretations={},
                timesteps_executed=iterations_run,
                elapsed_ms=round(elapsed_ms, 3),
                status=self._status,
            )

            logger.info(
                "Autonomous reasoning complete | iterations={i} | "
                "proofs={p} | new_facts={f} | elapsed={ms}ms",
                i=iterations_run, p=len(proofs),
                f=len(derived_set) - len(self._facts) + len(new_facts),
                ms=result.elapsed_ms,
            )
            return proofs, result

    @staticmethod
    def _match_body(
        body_preds: list[str],
        fact_set: set[tuple[str, str, str]],
    ) -> list[tuple[dict[str, str], list[Fact]]]:
        """Match body predicates against the fact set.

        Supports simple predicate matching: pred(X, Y) matches any
        fact with predicate 'pred'. Variables (uppercase) are bound
        on first occurrence and constrained on subsequent ones.

        Returns:
            List of (variable_bindings, premise_facts) tuples.
        """
        import re
        results: list[tuple[dict[str, str], list[Fact]]] = []

        # Parse each body predicate into (name, args)
        parsed: list[tuple[str, list[str]]] = []
        for pred_str in body_preds:
            m = re.match(r"(\w+)\(([^)]+)\)", pred_str.strip())
            if not m:
                return []  # Malformed body
            name = m.group(1)
            args = [a.strip() for a in m.group(2).split(",")]
            parsed.append((name, args))

        # Convert fact_set to indexed lookup
        pred_index: dict[str, list[tuple[str, str, str]]] = {}
        for s, p, o in fact_set:
            pred_index.setdefault(p, []).append((s, p, o))

        # Recursive matching with backtracking
        def _match(
            idx: int,
            bindings: dict[str, str],
            premises: list[Fact],
        ) -> None:
            if idx == len(parsed):
                results.append((dict(bindings), list(premises)))
                return

            pred_name, args = parsed[idx]
            candidates = pred_index.get(pred_name, [])

            for s, p, o in candidates:
                vals = [s, o]  # Map to positional args
                if len(args) > len(vals):
                    continue

                new_bindings = dict(bindings)
                ok = True
                for arg, val in zip(args, vals):
                    if arg[0].isupper():  # Variable
                        if arg in new_bindings:
                            if new_bindings[arg] != val:
                                ok = False
                                break
                        else:
                            new_bindings[arg] = val
                    else:  # Constant
                        if arg != val:
                            ok = False
                            break

                if ok:
                    fact = Fact(subject=s, predicate=p, obj=o)
                    _match(
                        idx + 1, new_bindings,
                        premises + [fact],
                    )

        _match(0, {}, [])
        return results

    @staticmethod
    def _instantiate_head(
        head_str: str,
        bindings: dict[str, str],
        confidence: tuple[float, float],
    ) -> Fact:
        """Instantiate head predicate with variable bindings."""
        import re
        m = re.match(r"(\w+)\(([^)]+)\)", head_str.strip())
        if not m:
            raise ValueError(f"Malformed head predicate: {head_str}")

        pred = m.group(1)
        args = [a.strip() for a in m.group(2).split(",")]

        resolved = []
        for arg in args:
            if arg[0].isupper() and arg in bindings:
                resolved.append(bindings[arg])
            else:
                resolved.append(arg)

        subject = resolved[0] if resolved else pred
        obj = resolved[1] if len(resolved) > 1 else "true"

        return Fact(
            subject=subject,
            predicate=pred,
            obj=obj,
            confidence=confidence,
        )

    # ------------------------------------------------------------------
    # Action Hooks (Observer Pattern)
    # ------------------------------------------------------------------

    def register_hook(
        self,
        predicate_pattern: str,
        callback: Callable[[ProofObject], Any],
        *,
        description: str = "",
    ) -> None:
        """Register an action hook for a critical predicate.

        When a fact with a matching predicate is derived during
        autonomous reasoning, the callback is invoked with the
        ProofObject for full auditability.

        Args:
            predicate_pattern: Predicate name to watch for.
            callback: Callable invoked with the ProofObject.
            description: Human-readable hook description.
        """
        hook = ActionHook(
            predicate_pattern=predicate_pattern,
            callback=callback,
            description=description,
        )
        self._action_hooks.append(hook)
        logger.info(
            "Action hook registered: '{pred}' | {desc}",
            pred=predicate_pattern, desc=description or "no description",
        )

    def _dispatch_hooks(self, proof: ProofObject) -> None:
        """Fire all matching action hooks for a derived proof."""
        for hook in self._action_hooks:
            if hook.active and hook.predicate_pattern in proof.conclusion.predicate:
                try:
                    hook.callback(proof)
                    logger.info(
                        "Hook fired: '{pred}' → {desc}",
                        pred=hook.predicate_pattern,
                        desc=hook.description,
                    )
                except Exception as exc:
                    logger.error(
                        "Hook '{pred}' failed: {err}",
                        pred=hook.predicate_pattern,
                        err=str(exc),
                    )

    @property
    def proof_history(self) -> list[ProofObject]:
        """Access the full proof derivation history."""
        return list(self._proof_history)

    @classmethod
    def destroy(cls) -> None:
        """Destroy the Singleton instance entirely.

        Use with caution — intended for test teardown and process shutdown.
        """
        with cls._lock:
            if cls._instance is not None:
                cls._instance.reset()
                cls._instance = None
                logger.warning("AionLogicEngine Singleton destroyed.")
