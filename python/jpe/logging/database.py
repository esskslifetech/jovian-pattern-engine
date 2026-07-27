"""SQLite database layer for JPE.

Per the project plan: stores sessions, audio_files, patterns, comparisons,
connections, and events.
"""
from __future__ import annotations
import sqlite3
import json
import pickle
from pathlib import Path
from datetime import datetime
from typing import Optional, Iterable
import numpy as np

from ..core.logger import get_logger

log = get_logger("logging.database")


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    project_name TEXT,
    started_at TIMESTAMP,
    ended_at TIMESTAMP,
    notes TEXT
);
CREATE TABLE IF NOT EXISTS audio_files (
    id TEXT PRIMARY KEY,
    session_id TEXT REFERENCES sessions(id),
    file_path TEXT,
    source_mission TEXT,
    sample_rate INTEGER,
    duration_seconds REAL,
    loaded_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS patterns (
    id TEXT PRIMARY KEY,
    audio_file_id TEXT REFERENCES audio_files(id),
    session_id TEXT REFERENCES sessions(id),
    name TEXT,
    time_start REAL,
    time_end REAL,
    freq_low REAL,
    freq_high REAL,
    emission_type TEXT,
    periodicity REAL,
    feature_vector BLOB,
    metadata_json TEXT,
    created_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS comparisons (
    id TEXT PRIMARY KEY,
    pattern_a_id TEXT REFERENCES patterns(id),
    pattern_b_id TEXT REFERENCES patterns(id),
    dtw_distance REAL,
    correlation_peak REAL,
    spectral_flux_dist REAL,
    chroma_similarity REAL,
    composite_score REAL,
    details_json TEXT,
    compared_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS connections (
    id TEXT PRIMARY KEY,
    pattern_a_id TEXT REFERENCES patterns(id),
    pattern_b_id TEXT REFERENCES patterns(id),
    connection_type TEXT,
    weight REAL,
    discovered_at TIMESTAMP
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT REFERENCES sessions(id),
    timestamp TIMESTAMP,
    event_type TEXT,
    description TEXT,
    details_json TEXT
);
"""


class Database:
    """Thin SQLite wrapper."""

    def __init__(self, path: str | Path = "data/jpe_sessions.db"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: Optional[sqlite3.Connection] = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *args):
        self.close()

    def connect(self) -> None:
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._conn.commit()
        log.info(f"Database connected at {self.path}")

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        return self._conn

    # ---- Sessions ----
    def add_session(self, session_id: str, project_name: str,
                     notes: str = "") -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO sessions VALUES (?, ?, ?, ?, ?)",
            (session_id, project_name, datetime.now().isoformat(), None, notes)
        )
        self.conn.commit()

    def end_session(self, session_id: str) -> None:
        self.conn.execute(
            "UPDATE sessions SET ended_at = ? WHERE id = ?",
            (datetime.now().isoformat(), session_id)
        )
        self.conn.commit()

    # ---- Audio files ----
    def add_audio_file(self, file_id: str, session_id: str, file_path: str,
                        mission: str, sample_rate: int, duration: float) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO audio_files VALUES (?, ?, ?, ?, ?, ?, ?)",
            (file_id, session_id, file_path, mission, sample_rate, duration,
             datetime.now().isoformat())
        )
        self.conn.commit()

    # ---- Patterns ----
    def add_pattern(self, pattern: "Pattern", session_id: str = "",
                    audio_file_id: str = "") -> None:  # noqa: F821
        fv = pickle.dumps(pattern.feature_vector) if pattern.feature_vector is not None else None
        meta = json.dumps(pattern.metadata)
        self.conn.execute(
            "INSERT OR REPLACE INTO patterns VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (pattern.id, audio_file_id, session_id, pattern.name,
             pattern.time_start, pattern.time_end,
             pattern.freq_low, pattern.freq_high,
             pattern.emission_type, pattern.periodicity,
             fv, meta, pattern.created_at.isoformat())
        )
        self.conn.commit()

    def get_pattern(self, pattern_id: str) -> dict:
        row = self.conn.execute(
            "SELECT * FROM patterns WHERE id = ?", (pattern_id,)
        ).fetchone()
        return dict(row) if row else {}

    def list_patterns(self, session_id: str = "") -> list[dict]:
        if session_id:
            rows = self.conn.execute(
                "SELECT * FROM patterns WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM patterns ORDER BY created_at"
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Comparisons ----
    def add_comparison(self, comp_id: str, a_id: str, b_id: str,
                        result: "ComparisonResult") -> None:  # noqa: F821
        self.conn.execute(
            "INSERT OR REPLACE INTO comparisons VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (comp_id, a_id, b_id,
             result.scores.get("dtw"),
             result.scores.get("cross_correlation"),
             result.scores.get("spectral_flux"),
             result.scores.get("chroma"),
             result.composite,
             json.dumps(result.details, default=str),
             result.timestamp.isoformat())
        )
        self.conn.commit()

    # ---- Connections ----
    def add_connection(self, conn_id: str, a_id: str, b_id: str,
                        type_: str, weight: float) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO connections VALUES (?, ?, ?, ?, ?, ?)",
            (conn_id, a_id, b_id, type_, weight, datetime.now().isoformat())
        )
        self.conn.commit()

    # ---- Events ----
    def log_event(self, session_id: str, event_type: str, description: str,
                   details: dict | None = None) -> None:
        self.conn.execute(
            "INSERT INTO events (session_id, timestamp, event_type, description, details_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, datetime.now().isoformat(), event_type, description,
             json.dumps(details or {}, default=str))
        )
        self.conn.commit()

    def get_events(self, session_id: str = "", limit: int = 500) -> list[dict]:
        if session_id:
            rows = self.conn.execute(
                "SELECT * FROM events WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Stats ----
    def stats(self) -> dict:
        out = {}
        for tbl in ("sessions", "audio_files", "patterns", "comparisons", "connections", "events"):
            row = self.conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()
            out[tbl] = row["c"]
        return out
