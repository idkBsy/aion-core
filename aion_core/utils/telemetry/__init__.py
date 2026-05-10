"""AION-CORE Structured Telemetry and Logging Configuration.

Configures Loguru for structured, JSON-capable logging across all
AION-CORE subsystems. Provides a centralized telemetry interface
for performance monitoring and diagnostics.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

from loguru import logger

# ============================================================================
# Constants
# ============================================================================

_LOG_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "logs"
_LOG_FORMAT: Final[str] = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>"
)
_LOG_ROTATION: Final[str] = "10 MB"
_LOG_RETENTION: Final[str] = "7 days"


def configure_logging(
    *,
    level: str = "DEBUG",
    log_dir: Path | None = None,
    json_output: bool = False,
) -> None:
    """Configure AION-CORE structured logging.

    Sets up dual-sink logging: stderr for development and rotating
    file sink for production telemetry.

    Args:
        level: Minimum log level (TRACE, DEBUG, INFO, WARNING, ERROR).
        log_dir: Override directory for log files. Defaults to project logs/.
        json_output: If True, emit structured JSON logs to file.
    """
    target_dir = log_dir or _LOG_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    # Remove default Loguru handler
    logger.remove()

    # Console sink (colorized)
    logger.add(
        sys.stderr,
        format=_LOG_FORMAT,
        level=level,
        colorize=True,
    )

    # File sink (rotating)
    logger.add(
        str(target_dir / "aion_core.log"),
        format=_LOG_FORMAT,
        level=level,
        rotation=_LOG_ROTATION,
        retention=_LOG_RETENTION,
        compression="gz",
        serialize=json_output,
        enqueue=True,  # Thread-safe async writes
    )

    logger.info(
        "Telemetry configured | level={lvl} | dir={d} | json={j}",
        lvl=level,
        d=str(target_dir),
        j=json_output,
    )
