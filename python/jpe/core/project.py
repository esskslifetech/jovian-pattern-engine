"""Project / session orchestrator."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import uuid
from typing import Optional

from .config import config
from .logger import get_logger
from ..pattern.pattern_model import Pattern
from ..pattern.catalog import PatternCatalog
from ..pattern.connector import PatternConnector, ConnectionGraph
from ..comparison.comparator import PatternComparator, ComparisonResult
from ..comparison.matrix import ComparisonMatrix
from ..logging.database import Database
from ..logging.pattern_logger import PatternLogger
from ..logging.session_log import SessionLog
from ..audio.loader import AudioLoader

log = get_logger("core.project")


@dataclass
class AudioFileEntry:
    id: str
    path: Path
    sample_rate: int = 0
    duration: float = 0.0
    mission: str = ""
    loaded_at: datetime = field(default_factory=datetime.now)


class Project:
    """Root container for a JPE session.

    Holds audio files, patterns, comparisons, connections, and the
    database / log wiring.
    """

    def __init__(self, name: str = "Untitled",
                  db_path: Optional[Path] = None,
                  log_dir: Optional[Path] = None):
        self.name = name
        self.id = f"PROJ-{uuid.uuid4().hex[:8]}"
        self.created_at = datetime.now()
        self.audio_files: list[AudioFileEntry] = []
        self.catalog = PatternCatalog()
        self.comparisons: list[ComparisonResult] = []
        self.connection_graph: Optional[ConnectionGraph] = None
        self.comparison_matrix: Optional[ComparisonMatrix] = None
        db_path = db_path or config.database_path
        log_dir = log_dir or Path("data/logs")
        self.db = Database(db_path)
        self.db.connect()
        self.pattern_logger = PatternLogger(self.db, log_dir / "patterns.jsonl")
        self.session_log = SessionLog(log_dir)
        self.db.add_session(self.id, name)
        self.session_log.write(f"Project created: {name} (id={self.id})")

    def add_audio_file(self, path: Path | str, mission: str = "") -> AudioFileEntry:
        loader = AudioLoader()
        try:
            audio, sr = loader.load(path)
        except Exception as e:
            log.error(f"Failed to load {path}: {e}")
            raise
        entry = AudioFileEntry(
            id=f"AUDIO-{uuid.uuid4().hex[:8]}",
            path=Path(path),
            sample_rate=sr,
            duration=loader.last_duration,
            mission=mission,
        )
        self.audio_files.append(entry)
        self.db.add_audio_file(entry.id, self.id, str(entry.path), mission, sr,
                                loader.last_duration)
        self.db.log_event(self.id, "load", f"Loaded {entry.path.name}",
                          {"path": str(entry.path), "sr": sr,
                           "duration": loader.last_duration})
        self.session_log.write(f"Loaded audio: {entry.path.name} (sr={sr}, "
                                f"dur={loader.last_duration:.2f}s)")
        return entry

    def add_patterns(self, patterns: list[Pattern]) -> None:
        for p in patterns:
            self.catalog.add(p)
            self.db.add_pattern(p, session_id=self.id)
            self.pattern_logger.log("extract", p.id, p.name,
                                     details={"freq_low": p.freq_low,
                                              "freq_high": p.freq_high,
                                              "emission_type": p.emission_type},
                                     session_id=self.id)
        self.session_log.write(f"Added {len(patterns)} patterns (total: {len(self.catalog)})")

    def compare_all(self) -> ComparisonMatrix:
        cmp = PatternComparator()
        m = ComparisonMatrix()
        m.build(self.catalog.all(), cmp)
        self.comparison_matrix = m
        self.comparisons = m.results
        for i, r in enumerate(m.results):
            self.db.add_comparison(f"C-{i:05d}", r.pattern_a_id, r.pattern_b_id, r)
        self.session_log.write(f"Performed {len(m.results)} pairwise comparisons")
        return m

    def build_connection_graph(self, methods: list[str] = None) -> ConnectionGraph:
        pc = PatternConnector()
        g = pc.find_connections(self.catalog.all(), methods)
        self.connection_graph = g
        for i, e in enumerate(g.edges):
            self.db.add_connection(f"CON-{i:05d}", e.source_id, e.target_id,
                                    e.connection_type, e.weight)
        self.session_log.write(f"Built connection graph: {len(g.nodes)} nodes, "
                                f"{len(g.edges)} edges")
        return g

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.catalog.save(path / "patterns.json")
        if self.connection_graph is not None:
            import json
            (path / "connections.json").write_text(
                json.dumps(self.connection_graph.to_json(), indent=2)
            )
        self.session_log.write(f"Project saved to {path}")

    def close(self) -> None:
        self.db.end_session(self.id)
        self.session_log.close()
        self.pattern_logger.close()
        self.db.close()
