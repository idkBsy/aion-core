"""AION-CORE IPC Bridge: Zero-Trust Unix Domain Socket Client.

Implements a connect-per-message IPC pattern to the Rust Nexus-Bridge.
Each call creates a fresh UDS connection, performs a 32-byte nonce
challenge-response handshake, transmits a single JSON frame, and
disconnects. This design was chosen over persistent connections to
eliminate shared-socket state and the deadlock surface that comes with it.

Backpressure Handling:
    When the Rust side's MPSC channel is saturated, it returns
    {"status": "backpressure"} instead of accepting the record.
    This bridge retries with exponential backoff (50ms × 2^n, max 5
    attempts) — providing cooperative flow control without shared memory
    or cross-language locking primitives.

Security Model:
    Socket path is resolved via $XDG_RUNTIME_DIR (never hardcoded).
    umask(0o077) on the server side restricts the socket to owner-only.
    The nonce handshake prevents replay attacks on the local domain.
"""

from __future__ import annotations

import json
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

import select

from loguru import logger

# ---------------------------------------------------------------------------
# Protocol Constants
# The 32-byte nonce matches the Rust server's HANDSHAKE_NONCE_SIZE.
# Backpressure retry parameters are calibrated for 20K pkt/s bursts:
# worst-case total delay = 50 + 100 + 200 + 400 + 800 = 1.55 seconds,
# which is well within the pipeline's buffering capacity.
# ---------------------------------------------------------------------------

_HANDSHAKE_NONCE_SIZE: Final[int] = 32
_RECV_BUFFER_SIZE: Final[int] = 65536
_CONNECT_TIMEOUT_SEC: Final[float] = 2.0
_MAX_MSG_SIZE: Final[int] = 65536
_MAX_BACKPRESSURE_RETRIES: Final[int] = 5
_BACKPRESSURE_BASE_DELAY_SEC: Final[float] = 0.05


def _default_socket_path() -> str:
    """Resolve socket path via XDG_RUNTIME_DIR (Zero-Trust compliant)."""
    xdg = os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return str(Path(xdg) / "aion" / "nexus.sock")


def _get_shared_secret() -> bytes:
    """Load shared secret from environment or use dev default."""
    secret = os.environ.get(
        "AION_IPC_SECRET",
        "aion-default-dev-secret-change-me!!",
    )
    return secret.encode("utf-8")


# ============================================================================
# Data Models
# ============================================================================

@dataclass(frozen=True, slots=True)
class IpcMessage:
    """Message envelope for Nexus-Bridge IPC communication."""

    msg_type: str
    payload: dict[str, Any]

    def to_bytes(self) -> bytes:
        """Serialize to JSON bytes for socket transmission."""
        raw = json.dumps({
            "msg_type": self.msg_type,
            "payload": self.payload,
        }).encode("utf-8")
        if len(raw) > _MAX_MSG_SIZE:
            raise ValueError(
                f"Message exceeds max size ({len(raw)} > {_MAX_MSG_SIZE})"
            )
        return raw


@dataclass(frozen=True, slots=True)
class IpcResponse:
    """Response from the Nexus-Bridge orchestrator."""

    status: str
    data: dict[str, Any]
    latency_us: float


# ============================================================================
# Hardened IPC Client
# ============================================================================

class NexusBridgeClient:
    """Security-hardened Unix Domain Socket client for Nexus-Bridge IPC.

    Implements nonce-based challenge-response handshake authentication
    before any data transmission. Socket path defaults to
    $XDG_RUNTIME_DIR/aion/nexus.sock (0600 permissions).

    Example:
        >>> client = NexusBridgeClient()
        >>> response = client.send(IpcMessage(
        ...     msg_type="telemetry",
        ...     payload={"event_type": "cpu_usage", "metric_value": 95.2}
        ... ))
        >>> print(response.status)
    """

    def __init__(self, socket_path: str | None = None) -> None:
        self._socket_path = socket_path or _default_socket_path()
        self._secret = _get_shared_secret()

    @staticmethod
    def _recv_complete(
        sock: socket.socket,
        max_size: int = _RECV_BUFFER_SIZE,
        timeout_sec: float = _CONNECT_TIMEOUT_SEC,
    ) -> bytes:
        """Accumulating recv-loop for burst-safe JSON reception.

        Under high-frequency telemetry bursts, UDS stream sockets may
        fragment JSON payloads across multiple kernel buffers. This
        method accumulates data until a complete JSON object is received
        or the timeout expires.

        Args:
            sock: Connected socket to read from.
            max_size: Maximum bytes to accumulate before rejecting.
            timeout_sec: Maximum wall-clock seconds to wait.

        Returns:
            Complete message bytes.

        Raises:
            TimeoutError: If no complete message within timeout.
            ValueError: If accumulated data exceeds max_size.
        """
        buf = bytearray()
        deadline = time.monotonic() + timeout_sec

        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                if buf:
                    return bytes(buf)  # Return what we have
                raise TimeoutError("Recv timed out waiting for complete message")

            ready, _, _ = select.select([sock], [], [], min(remaining, 0.1))
            if not ready:
                # If we already have data, try to parse it
                if buf:
                    try:
                        json.loads(buf.decode("utf-8"))
                        return bytes(buf)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                continue

            chunk = sock.recv(4096)
            if not chunk:
                break  # Connection closed
            buf.extend(chunk)

            if len(buf) > max_size:
                raise ValueError(
                    f"Message exceeds max size ({len(buf)} > {max_size})"
                )

            # Try to parse as complete JSON
            try:
                json.loads(buf.decode("utf-8"))
                return bytes(buf)
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue  # Need more data

        return bytes(buf)

    def _perform_handshake(self, sock: socket.socket) -> None:
        """Execute nonce-based authentication handshake.

        Raises:
            ConnectionError: If handshake fails or nonce is invalid.
        """
        # Receive 32-byte nonce challenge
        nonce = sock.recv(_HANDSHAKE_NONCE_SIZE)
        if len(nonce) != _HANDSHAKE_NONCE_SIZE:
            raise ConnectionError(
                f"Invalid handshake nonce: expected {_HANDSHAKE_NONCE_SIZE} "
                f"bytes, got {len(nonce)}"
            )

        # Compute XOR response with shared secret
        response = bytes(
            b ^ self._secret[i % len(self._secret)]
            for i, b in enumerate(nonce)
        )
        sock.sendall(response)
        logger.debug("Handshake response sent ({n} bytes)", n=len(response))

    def send(self, message: IpcMessage) -> IpcResponse:
        """Send an authenticated message to Nexus-Bridge with backpressure handling.

        Performs handshake, transmits message, and returns response.
        If the server reports backpressure (channel full), retries with
        exponential backoff up to _MAX_BACKPRESSURE_RETRIES times.

        Args:
            message: The IPC message to transmit.

        Returns:
            IpcResponse with status and round-trip latency.

        Raises:
            ConnectionError: If Nexus-Bridge is unreachable or handshake fails.
            TimeoutError: If connection exceeds timeout.
            ValueError: If message exceeds size limit.
        """
        for attempt in range(_MAX_BACKPRESSURE_RETRIES + 1):
            t_start = time.perf_counter_ns()
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(_CONNECT_TIMEOUT_SEC)

            try:
                sock.connect(self._socket_path)
                self._perform_handshake(sock)

                sock.sendall(message.to_bytes())
                raw = self._recv_complete(sock)
                response_data = json.loads(raw.decode("utf-8")) if raw else {}

                latency_us = (time.perf_counter_ns() - t_start) / 1_000
                status = response_data.get("status", "unknown")

                # Handle backpressure with exponential backoff
                if status == "backpressure" and attempt < _MAX_BACKPRESSURE_RETRIES:
                    delay = _BACKPRESSURE_BASE_DELAY_SEC * (2 ** attempt)
                    logger.warning(
                        "Backpressure from Nexus-Bridge | retry={a}/{max} | "
                        "delay={d:.0f}ms",
                        a=attempt + 1,
                        max=_MAX_BACKPRESSURE_RETRIES,
                        d=delay * 1000,
                    )
                    time.sleep(delay)
                    continue

                logger.debug(
                    "IPC round-trip | type={t} | latency={us:.1f}us | status={s}",
                    t=message.msg_type,
                    us=latency_us,
                    s=status,
                )

                return IpcResponse(
                    status=status,
                    data=response_data,
                    latency_us=round(latency_us, 1),
                )

            except FileNotFoundError:
                raise ConnectionError(
                    f"Nexus-Bridge socket not found at {self._socket_path}. "
                    "Ensure the Rust orchestrator is running."
                )
            except socket.timeout:
                raise TimeoutError(
                    f"IPC connection timed out after {_CONNECT_TIMEOUT_SEC}s."
                )
            finally:
                sock.close()

        # Exhausted retries
        return IpcResponse(
            status="backpressure",
            data={"status": "backpressure", "retries_exhausted": True},
            latency_us=0.0,
        )

    def is_alive(self) -> bool:
        """Check if Nexus-Bridge is reachable and handshake succeeds."""
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(0.5)
            sock.connect(self._socket_path)
            self._perform_handshake(sock)
            sock.close()
            return True
        except (ConnectionError, FileNotFoundError, OSError, socket.timeout):
            return False
