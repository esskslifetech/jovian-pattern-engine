"""Pattern catalog / library."""
from __future__ import annotations
from typing import Iterator, Optional
from pathlib import Path
import json

from .pattern_model import Pattern
from ..core.logger import get_logger

log = get_logger("pattern.catalog")


class PatternCatalog:
    """An in-memory + on-disk collection of Patterns."""

    def __init__(self):
        self._patterns: dict[str, Pattern] = {}

    def __len__(self) -> int:
        return len(self._patterns)

    def __iter__(self) -> Iterator[Pattern]:
        return iter(self._patterns.values())

    def __getitem__(self, key: str) -> Pattern:
        return self._patterns[key]

    def add(self, pattern: Pattern) -> None:
        self._patterns[pattern.id] = pattern
        log.debug(f"Added pattern {pattern.id} ({pattern.name})")

    def remove(self, pattern_id: str) -> None:
        self._patterns.pop(pattern_id, None)

    def clear(self) -> None:
        self._patterns.clear()

    def all(self) -> list[Pattern]:
        return list(self._patterns.values())

    def filter(self, **kwargs) -> list[Pattern]:
        out = []
        for p in self._patterns.values():
            match = True
            for k, v in kwargs.items():
                if not hasattr(p, k):
                    match = False; break
                if getattr(p, k) != v:
                    match = False; break
            if match:
                out.append(p)
        return out

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump([p.to_dict() for p in self._patterns.values()], f, indent=2, default=str)
        log.info(f"Saved {len(self._patterns)} patterns to {path}")

    @classmethod
    def load(cls, path: Path | str) -> "PatternCatalog":
        cat = cls()
        path = Path(path)
        if not path.exists():
            return cat
        with open(path) as f:
            data = json.load(f)
        for d in data:
            cat.add(Pattern.from_dict(d))
        log.info(f"Loaded {len(cat)} patterns from {path}")
        return cat
