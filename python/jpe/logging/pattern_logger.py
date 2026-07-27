"""Pattern event logger (text + database)."""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from .database import Database
from ..core.logger import get_logger

log = get_logger("logging.pattern")


class PatternLogger:
    """Logs pattern events. Writes both to a JSON-lines file and the database."""

    def __init__(self, db: Optional[Database] = None,
                 log_path: Path | str = "data/logs/patterns.jsonl"):
        self.db = db
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.log_path, "a", buffering=1)

    def log(self, event_type: str, pattern_id: str, description: str,
             details: dict | None = None, session_id: str = "") -> None:
        rec = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "event": event_type,
            "pattern_id": pattern_id,
            "description": description,
            "details": details or {},
        }
        self._fh.write(json.dumps(rec) + "\n")
        if self.db is not None:
            self.db.log_event(session_id, event_type, description, details)

    def close(self) -> None:
        if self._fh is not None and not self._fh.closed:
            self._fh.close()

    def __del__(self):
        try: self.close()
        except Exception: pass
