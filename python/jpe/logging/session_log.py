"""Session-wide audit log."""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path

from ..core.logger import get_logger

log = get_logger("logging.session")


class SessionLog:
    """Human-readable per-session audit trail."""

    def __init__(self, log_dir: Path | str = "data/logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"session_{ts}.log"
        self._fh = open(self.path, "a", buffering=1)
        self.start = datetime.now()

    def write(self, msg: str) -> None:
        ts = datetime.now().isoformat(timespec="seconds")
        self._fh.write(f"[{ts}] {msg}\n")

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()
        log.info(f"Session log saved to {self.path}")
