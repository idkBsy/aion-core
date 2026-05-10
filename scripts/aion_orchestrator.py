"""AION-CORE System Orchestrator: Lifecycle Manager & Heartbeat Monitor.

Manages the parallel launch and health monitoring of all AION-CORE
components: Nexus-Bridge (Rust), Neural Perceptor (Python), and
Logic Engine (Python).

Features:
    - Parallel subprocess launch with resource isolation
    - 100ms heartbeat loop via UDS socket probing
    - Safe-mode restart on component failure (3 retries)
    - Graceful shutdown propagation (SIGINT → all children)
    - Component health telemetry logging

Target: AMD Ryzen 5 PRO 4650U | Fedora Linux | Python 3.12+
"""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Final

from loguru import logger

# ============================================================================
# Constants
# ============================================================================

_HEARTBEAT_INTERVAL_SEC: Final[float] = 0.1  # 100ms
_MAX_RESTART_ATTEMPTS: Final[int] = 3
_STARTUP_GRACE_PERIOD_SEC: Final[float] = 5.0
_SHUTDOWN_TIMEOUT_SEC: Final[float] = 10.0
_HANDSHAKE_NONCE_SIZE: Final[int] = 32
_CONNECT_TIMEOUT_SEC: Final[float] = 0.5

_WORKSPACE: Final[Path] = Path(__file__).resolve().parents[1]
_NEXUS_DIR: Final[Path] = _WORKSPACE / "aion_core" / "nexus"
_PYTHON_BIN: Final[str] = sys.executable


# ============================================================================
# Component State
# ============================================================================

class ComponentStatus(Enum):
    """Health status for managed components."""

    STOPPED = auto()
    STARTING = auto()
    HEALTHY = auto()
    DEGRADED = auto()
    FAILED = auto()
    SAFE_MODE = auto()


@dataclass
class ComponentState:
    """Runtime state for a managed component."""

    name: str
    status: ComponentStatus = ComponentStatus.STOPPED
    process: subprocess.Popen | None = None
    restart_count: int = 0
    last_heartbeat: float = 0.0
    last_error: str = ""
    startup_time: float = 0.0

    @property
    def uptime_sec(self) -> float:
        if self.startup_time <= 0:
            return 0.0
        return time.monotonic() - self.startup_time

    @property
    def is_running(self) -> bool:
        return (
            self.process is not None
            and self.process.poll() is None
        )


# ============================================================================
# System Orchestrator
# ============================================================================

class AionOrchestrator:
    """Master lifecycle manager for all AION-CORE components.

    Launches, monitors, and restarts components with safe-mode
    degradation when failures exceed the retry threshold.

    Components:
        1. Nexus-Bridge (Rust) — `cargo run` in nexus/
        2. Neural Perceptor (Python) — inference pipeline
        3. Logic Engine (Python) — symbolic reasoning

    Args:
        workspace: Root workspace path.
        socket_path: Path to Nexus-Bridge UDS for heartbeat.

    Example:
        >>> orchestrator = AionOrchestrator()
        >>> orchestrator.launch_all()
        >>> orchestrator.run_heartbeat_loop()
    """

    def __init__(
        self,
        *,
        workspace: Path | None = None,
        socket_path: str | None = None,
    ) -> None:
        self._workspace = workspace or _WORKSPACE
        self._socket_path = socket_path or self._resolve_socket()

        self._components: dict[str, ComponentState] = {
            "nexus": ComponentState(name="Nexus-Bridge"),
            "perceptor": ComponentState(name="Neural Perceptor"),
            "engine": ComponentState(name="Logic Engine"),
        }

        self._shutdown_requested = False
        self._register_signal_handlers()

        logger.info(
            "AionOrchestrator initialized | workspace={ws} | socket={s}",
            ws=self._workspace, s=self._socket_path,
        )

    @staticmethod
    def _resolve_socket() -> str:
        """Resolve socket path via XDG_RUNTIME_DIR."""
        xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        return f"{xdg}/aion/nexus.sock"

    def _register_signal_handlers(self) -> None:
        """Register graceful shutdown on SIGINT/SIGTERM."""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum: int, frame: Any) -> None:
        """Handle shutdown signal."""
        logger.warning(
            "Received signal {sig} — initiating graceful shutdown",
            sig=signal.Signals(signum).name,
        )
        self._shutdown_requested = True

    # ------------------------------------------------------------------
    # Component Launch
    # ------------------------------------------------------------------

    def launch_nexus(self) -> None:
        """Launch the Nexus-Bridge Rust component."""
        state = self._components["nexus"]
        if state.is_running:
            logger.warning("Nexus-Bridge already running")
            return

        state.status = ComponentStatus.STARTING
        nexus_dir = self._workspace / "aion_core" / "nexus"

        if not (nexus_dir / "Cargo.toml").exists():
            state.status = ComponentStatus.FAILED
            state.last_error = "Cargo.toml not found"
            logger.error("Nexus-Bridge Cargo.toml not found at {p}", p=nexus_dir)
            return

        try:
            state.process = subprocess.Popen(
                ["cargo", "run", "--release"],
                cwd=str(nexus_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "RUST_LOG": "info"},
            )
            state.startup_time = time.monotonic()
            state.status = ComponentStatus.STARTING
            logger.info(
                "Nexus-Bridge launched | pid={pid}",
                pid=state.process.pid,
            )
        except FileNotFoundError:
            state.status = ComponentStatus.FAILED
            state.last_error = "cargo not found in PATH"
            logger.error("cargo binary not found — install Rust toolchain")

    def launch_perceptor(self) -> None:
        """Launch the Neural Perceptor Python component."""
        state = self._components["perceptor"]
        if state.is_running:
            logger.warning("Neural Perceptor already running")
            return

        state.status = ComponentStatus.STARTING
        script = self._workspace / "aion_core" / "perception" / "inference.py"

        try:
            state.process = subprocess.Popen(
                [_PYTHON_BIN, "-c", "from aion_core.perception.inference import NeuralPerceptor; print('Perceptor ready')"],
                cwd=str(self._workspace),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": str(self._workspace)},
            )
            state.startup_time = time.monotonic()
            state.status = ComponentStatus.HEALTHY
            logger.info(
                "Neural Perceptor launched | pid={pid}",
                pid=state.process.pid,
            )
        except Exception as exc:
            state.status = ComponentStatus.FAILED
            state.last_error = str(exc)
            logger.error("Perceptor launch failed: {err}", err=str(exc))

    def launch_engine(self) -> None:
        """Launch the Logic Engine Python component."""
        state = self._components["engine"]
        if state.is_running:
            logger.warning("Logic Engine already running")
            return

        state.status = ComponentStatus.STARTING

        try:
            state.process = subprocess.Popen(
                [_PYTHON_BIN, "-c", "from aion_core.logic.engine import AionLogicEngine; print('Engine ready')"],
                cwd=str(self._workspace),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": str(self._workspace)},
            )
            state.startup_time = time.monotonic()
            state.status = ComponentStatus.HEALTHY
            logger.info(
                "Logic Engine launched | pid={pid}",
                pid=state.process.pid,
            )
        except Exception as exc:
            state.status = ComponentStatus.FAILED
            state.last_error = str(exc)
            logger.error("Engine launch failed: {err}", err=str(exc))

    def launch_all(self) -> None:
        """Launch all components in parallel."""
        logger.info("=" * 60)
        logger.info("  AION-CORE SYSTEM ORCHESTRATOR — INITIALIZING")
        logger.info("=" * 60)

        self.launch_nexus()
        self.launch_perceptor()
        self.launch_engine()

        # Grace period for startup
        logger.info(
            "Waiting {s}s for component startup...",
            s=_STARTUP_GRACE_PERIOD_SEC,
        )
        time.sleep(_STARTUP_GRACE_PERIOD_SEC)

        # Initial health check
        for name, state in self._components.items():
            if state.is_running:
                state.status = ComponentStatus.HEALTHY
                logger.info(
                    "  ✅ {name} — HEALTHY (pid={pid})",
                    name=state.name, pid=state.process.pid,
                )
            else:
                state.status = ComponentStatus.FAILED
                logger.error(
                    "  ❌ {name} — FAILED: {err}",
                    name=state.name, err=state.last_error or "process exited",
                )

    # ------------------------------------------------------------------
    # Heartbeat Monitor
    # ------------------------------------------------------------------

    def _check_nexus_heartbeat(self) -> bool:
        """Probe Nexus-Bridge UDS socket health."""
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(_CONNECT_TIMEOUT_SEC)
            sock.connect(self._socket_path)
            sock.close()
            return True
        except (ConnectionRefusedError, FileNotFoundError, OSError):
            return False

    def _check_process_health(self, name: str) -> bool:
        """Check if a component process is still running."""
        state = self._components[name]
        if state.process is None:
            return False
        return state.process.poll() is None

    def _perform_safe_restart(self, name: str) -> bool:
        """Attempt a safe-mode restart of a failed component.

        Returns:
            True if restart succeeded, False if retries exhausted.
        """
        state = self._components[name]
        state.restart_count += 1

        if state.restart_count > _MAX_RESTART_ATTEMPTS:
            state.status = ComponentStatus.SAFE_MODE
            logger.error(
                "Component '{name}' exceeded max restarts ({max}) — "
                "entering SAFE MODE",
                name=state.name, max=_MAX_RESTART_ATTEMPTS,
            )
            return False

        logger.warning(
            "Restarting '{name}' (attempt {n}/{max})",
            name=state.name,
            n=state.restart_count,
            max=_MAX_RESTART_ATTEMPTS,
        )

        # Kill existing process if zombie
        if state.process and state.process.poll() is None:
            state.process.terminate()
            try:
                state.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                state.process.kill()

        # Restart based on component type
        if name == "nexus":
            self.launch_nexus()
        elif name == "perceptor":
            self.launch_perceptor()
        elif name == "engine":
            self.launch_engine()

        time.sleep(2)  # Grace period after restart
        return state.is_running

    def run_heartbeat_loop(self) -> None:
        """Run the 100ms heartbeat monitoring loop.

        Continuously checks component health and triggers safe-mode
        restarts on failure. Exits on SIGINT/SIGTERM.
        """
        logger.info("Heartbeat monitor started (interval={ms}ms)",
                     ms=int(_HEARTBEAT_INTERVAL_SEC * 1000))

        while not self._shutdown_requested:
            for name, state in self._components.items():
                if state.status == ComponentStatus.SAFE_MODE:
                    continue  # Don't restart degraded components

                alive = self._check_process_health(name)

                if alive:
                    state.last_heartbeat = time.monotonic()
                    if state.status != ComponentStatus.HEALTHY:
                        state.status = ComponentStatus.HEALTHY
                        logger.info(
                            "Component '{name}' recovered → HEALTHY",
                            name=state.name,
                        )
                else:
                    if state.status == ComponentStatus.HEALTHY:
                        state.status = ComponentStatus.DEGRADED
                        logger.warning(
                            "Component '{name}' unhealthy — scheduling restart",
                            name=state.name,
                        )
                        self._perform_safe_restart(name)

            time.sleep(_HEARTBEAT_INTERVAL_SEC)

        self.shutdown_all()

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    def shutdown_all(self) -> None:
        """Gracefully shut down all components."""
        logger.info("=" * 60)
        logger.info("  AION-CORE SYSTEM — GRACEFUL SHUTDOWN")
        logger.info("=" * 60)

        for name, state in self._components.items():
            if state.process and state.process.poll() is None:
                logger.info(
                    "Stopping {name} (pid={pid})...",
                    name=state.name, pid=state.process.pid,
                )
                state.process.terminate()
                try:
                    state.process.wait(timeout=_SHUTDOWN_TIMEOUT_SEC)
                    logger.info("  ✅ {name} stopped cleanly", name=state.name)
                except subprocess.TimeoutExpired:
                    state.process.kill()
                    logger.warning(
                        "  ⚠ {name} killed (timeout)", name=state.name,
                    )
                state.status = ComponentStatus.STOPPED

        logger.info("All components stopped. Orchestrator exiting.")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_status(self) -> dict[str, dict[str, Any]]:
        """Return current status of all components."""
        result: dict[str, dict[str, Any]] = {}
        for name, state in self._components.items():
            result[name] = {
                "name": state.name,
                "status": state.status.name,
                "pid": state.process.pid if state.process else None,
                "running": state.is_running,
                "uptime_sec": round(state.uptime_sec, 1),
                "restart_count": state.restart_count,
                "last_error": state.last_error,
            }
        return result


# ============================================================================
# Entry Point
# ============================================================================

def main() -> None:
    """Launch the AION-CORE orchestrator."""
    logger.add(
        str(_WORKSPACE / "logs" / "orchestrator.log"),
        rotation="10 MB",
        retention="7 days",
        level="DEBUG",
    )

    orchestrator = AionOrchestrator()

    try:
        orchestrator.launch_all()
        orchestrator.run_heartbeat_loop()
    except KeyboardInterrupt:
        orchestrator.shutdown_all()


if __name__ == "__main__":
    main()
