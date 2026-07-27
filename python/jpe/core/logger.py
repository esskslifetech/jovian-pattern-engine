"""Logging configuration."""
from __future__ import annotations
import logging
import logging.handlers
import sys
from pathlib import Path

_LOGGERS: dict[str, logging.Logger] = {}
_INITIALIZED = False


def setup_logging(level: str = "info", log_file: Path | None = None) -> None:
    """Initialize root JPE logger. Idempotent."""
    global _INITIALIZED
    if _INITIALIZED:
        return

    root = logging.getLogger("jpe")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.propagate = False

    # Console handler
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    ))
    root.addHandler(ch)

    # Optional file handler
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            log_file, maxBytes=2_000_000, backupCount=3
        )
        fh.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
        ))
        root.addHandler(fh)

    _INITIALIZED = True


def get_logger(name: str) -> logging.Logger:
    if not _INITIALIZED:
        setup_logging()
    if name not in _LOGGERS:
        _LOGGERS[name] = logging.getLogger(f"jpe.{name}")
    return _LOGGERS[name]
