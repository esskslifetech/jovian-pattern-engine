"""Pattern connector: discovers relationships between patterns.

Builds a graph of related patterns using multiple methods:
spectral_similar, temporal_recur, cross_file, harmonic, modulation, ml_cluster.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Optional
import numpy as np
import networkx as nx

from .pattern_model import Pattern
from ..core.config import config
from ..core.logger import get_logger

log = get_logger("pattern.connector")


@dataclass
class ConnectionEdge:
    source_id: str
    target_id: str
    weight: float
    connection_type: str
    details: dict = field(default_factory=dict)


class ConnectionGraph:
    """NetworkX-backed graph of pattern relationships."""

    def __init__(self):
        self.nodes: dict[str, Pattern] = {}
        self.edges: list[ConnectionEdge] = []

    @property
    def graph(self) -> nx.Graph:
        g = nx.Graph()
        for pid, p in self.nodes.items():
            g.add_node(pid, name=p.name, source=p.source_file)
        for e in self.edges:
            g.add_edge(e.source_id, e.target_id,
                        weight=e.weight, type=e.connection_type,
                        **e.details)
        return g

    def add_node(self, pattern: Pattern) -> None:
        self.nodes[pattern.id] = pattern

    def add_edge(self, a_id: str, b_id: str, weight: float,
                  type_: str = "unknown", **details) -> None:
        self.edges.append(ConnectionEdge(
            source_id=a_id, target_id=b_id, weight=weight,
            connection_type=type_, details=details,
        ))

    def communities(self) -> list[list[str]]:
        g = self.graph
        if len(g) == 0:
            return []
        try:
            from networkx.algorithms.community import greedy_modularity_communities
            comms = list(greedy_modularity_communities(g))
            return [list(c) for c in comms]
        except Exception:
            return [list(g.nodes())]

    def to_json(self) -> dict:
        return {
            "nodes": [{"id": p.id, "name": p.name} for p in self.nodes.values()],
            "edges": [
                {"source": e.source_id, "target": e.target_id,
                 "weight": e.weight, "type": e.connection_type,
                 "details": e.details} for e in self.edges
            ],
        }


class PatternConnector:
    """Discovers connections between patterns across different sources."""

    def __init__(self,
                 spectral_threshold: float = None,
                 temporal_threshold: float = None,
                 enable_ml: bool = None):
        self.spectral_threshold = spectral_threshold or config.spectral_similarity_threshold
        self.temporal_threshold = temporal_threshold or config.temporal_recurrence_threshold
        self.enable_ml = enable_ml if enable_ml is not None else config.enable_ml_clustering

    def find_connections(self, patterns: list[Pattern],
                          methods: Optional[list[str]] = None) -> ConnectionGraph:
        if methods is None:
            methods = ["spectral_similar", "temporal_recur", "ml_cluster"]
        graph = ConnectionGraph()
        for p in patterns:
            graph.add_node(p)
        for method in methods:
            log.info(f"Finding connections via {method}...")
            if method == "spectral_similar":
                self._spectral(patterns, graph)
            elif method == "temporal_recur":
                self._temporal(patterns, graph)
            elif method == "cross_file":
                self._cross_file(patterns, graph)
            elif method == "cross_spectral":
                self._cross_spectral(patterns, graph)
            elif method == "harmonic":
                self._harmonic(patterns, graph)
            elif method == "modulation":
                self._modulation(patterns, graph)
            elif method == "ml_cluster":
                if self.enable_ml:
                    self._ml_cluster(patterns, graph)
        log.info(f"Connection graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges")
        return graph

    def _spectral(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        for i, p1 in enumerate(patterns):
            v1 = p1.spectral_signature
            if v1 is None: continue
            n1 = np.linalg.norm(v1) + 1e-9
            for p2 in patterns[i + 1:]:
                v2 = p2.spectral_signature
                if v2 is None: continue
                n2 = np.linalg.norm(v2) + 1e-9
                sim = float(np.dot(v1, v2) / (n1 * n2))
                if sim >= self.spectral_threshold:
                    graph.add_edge(p1.id, p2.id, weight=sim,
                                   type_="spectral", similarity=float(sim))

    def _temporal(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        """Group patterns that look like recurrences of the same shape."""
        from sklearn.cluster import DBSCAN
        if not patterns:
            return
        feats = np.stack([p.to_feature_vector() for p in patterns])
        # Normalize per-dim
        feats_n = feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)
        db = DBSCAN(eps=0.3, min_samples=2).fit(feats_n)
        labels = db.labels_
        from collections import defaultdict
        clusters = defaultdict(list)
        for label, p in zip(labels, patterns):
            clusters[label].append(p)
        for label, members in clusters.items():
            if label < 0: continue  # noise
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    graph.add_edge(a.id, b.id, weight=self.temporal_threshold,
                                   type_="temporal_recurrence", cluster=int(label))

    def _cross_file(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        from collections import defaultdict
        by_file = defaultdict(list)
        for p in patterns:
            if p.source_file:
                by_file[p.source_file].append(p)
        # For each pair of patterns from different files, check similarity.
        # Uses Pattern.compare() (feature-vector cosine).
        for i, p1 in enumerate(patterns):
            for p2 in patterns[i + 1:]:
                if p1.source_file and p2.source_file and p1.source_file != p2.source_file:
                    sim = p1.compare(p2)
                    if sim >= self.spectral_threshold:
                        graph.add_edge(p1.id, p2.id, weight=sim,
                                       type_="cross_file", similarity=float(sim))

    def _cross_spectral(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        """Cross-file edges based on actual spectral-signature similarity.

        This is the *data-space* analogue of _cross_file. It compares the
        64-bin averaged PSD rather than the 68-dim feature vector, so it
        answers "do these patterns have similar frequency content?" instead
        of "do they have similar envelopes?".

        WARNING: O(N^2) — only use for small corpora (<1000 patterns).
        """
        # Thresholds: 0.7 = strong, 0.5 = moderate
        thresh = 0.5
        for i, p1 in enumerate(patterns):
            for p2 in patterns[i + 1:]:
                if p1.source_file and p2.source_file and p1.source_file != p2.source_file:
                    sim = p1.compare_spectral(p2)
                    if sim >= thresh:
                        graph.add_edge(p1.id, p2.id, weight=sim,
                                       type_="cross_spectral",
                                       similarity=float(sim))

    def _harmonic(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        # Two patterns are harmonically related if one center freq is an integer
        # multiple of the other (within 5%)
        for i, p1 in enumerate(patterns):
            f1 = p1.center_freq_hz
            if f1 <= 0: continue
            for p2 in patterns[i + 1:]:
                f2 = p2.center_freq_hz
                if f2 <= 0: continue
                ratio = max(f1, f2) / min(f1, f2)
                nearest = round(ratio)
                if nearest >= 2 and abs(ratio - nearest) / nearest < 0.05:
                    graph.add_edge(p1.id, p2.id, weight=0.7,
                                   type_="harmonic", ratio=float(ratio))

    def _modulation(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        # Patterns with similar periodicity are modulation-related
        for i, p1 in enumerate(patterns):
            if p1.periodicity <= 0: continue
            for p2 in patterns[i + 1:]:
                if p2.periodicity <= 0: continue
                r = max(p1.periodicity, p2.periodicity) / min(p1.periodicity, p2.periodicity)
                if r < 1.2:
                    graph.add_edge(p1.id, p2.id, weight=0.5,
                                   type_="modulation", ratio=float(r))

    def _ml_cluster(self, patterns: list[Pattern], graph: ConnectionGraph) -> None:
        from sklearn.cluster import DBSCAN
        if len(patterns) < 2:
            return
        feats = np.stack([p.to_feature_vector() for p in patterns])
        labels = DBSCAN(eps=config.clustering_eps,
                         min_samples=config.clustering_min_samples).fit(feats).labels_
        from collections import defaultdict
        clusters = defaultdict(list)
        for label, p in zip(labels, patterns):
            clusters[label].append(p)
        for label, members in clusters.items():
            if label < 0: continue
            for i, a in enumerate(members):
                for b in members[i + 1:]:
                    graph.add_edge(a.id, b.id, weight=0.9,
                                   type_="ml_cluster", cluster=int(label))
