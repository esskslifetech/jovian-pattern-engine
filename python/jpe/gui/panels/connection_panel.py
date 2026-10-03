"""Pattern connection graph view (force-directed)."""
from __future__ import annotations
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                              QListWidget, QLabel, QFileDialog, QCheckBox,
                              QComboBox, QMessageBox)
from PyQt6.QtCore import Qt, QTimer
import numpy as np
import pyqtgraph as pg
import networkx as nx

from ...pattern.connector import PatternConnector


class ConnectionPanel(QWidget):
    def __init__(self, get_patterns_callable, parent=None):
        super().__init__(parent)
        self._get_patterns = get_patterns_callable
        self._graph = None
        self._timer = QTimer()
        self._timer.timeout.connect(self._step_layout)
        self._layout_steps = 0
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Controls
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Methods:"))
        self.method_combo = QComboBox()
        for m in ("spectral_similar", "temporal_recur", "cross_file",
                   "harmonic", "modulation", "ml_cluster"):
            self.method_combo.addItem(m)
        ctl.addWidget(self.method_combo)
        self.build_btn = QPushButton("Build graph")
        self.build_btn.setObjectName("primary")
        self.build_btn.clicked.connect(self.build)
        ctl.addWidget(self.build_btn)
        self.export_btn = QPushButton("Export PNG")
        self.export_btn.clicked.connect(self._export)
        ctl.addWidget(self.export_btn)
        layout.addLayout(ctl)
        # Graph view
        self.plot = pg.PlotWidget()
        self.plot.setBackground("#0a0a0f")
        self.plot.setAspectLocked(True)
        self.plot.showGrid(x=False, y=False)
        self.plot.setRange(xRange=(-10, 10), yRange=(-10, 10), padding=0.1)
        layout.addWidget(self.plot, stretch=1)
        # Stats
        self.stats_label = QLabel("No graph built yet.")
        layout.addWidget(self.stats_label)

    def build(self):
        patterns = self._get_patterns()
        if len(patterns) < 2:
            QMessageBox.information(self, "Not enough patterns",
                                     "Need at least 2 patterns to build a graph.")
            return
        pc = PatternConnector()
        method = self.method_combo.currentText()
        self._graph = pc.find_connections(patterns, [method])
        self._init_layout()
        self._draw()
        self.stats_label.setText(
            f"Nodes: {len(self._graph.nodes)}  |  "
            f"Edges: {len(self._graph.edges)}  |  "
            f"Method: {method}  |  "
            f"Communities: {len(self._graph.communities())}"
        )

    def _init_layout(self):
        """Use networkx spring layout as initial positions."""
        g = self._graph.graph
        if len(g) == 0:
            self._pos = {}
            return
        pos = nx.spring_layout(g, seed=42, k=0.6)
        self._pos = {n: np.array([p[0] * 10, p[1] * 10]) for n, p in pos.items()}
        self._vel = {n: np.zeros(2) for n in self._pos}

    def _step_layout(self):
        """One step of force-directed layout (for the live feel)."""
        if not self._pos:
            self._timer.stop()
            return
        g = self._graph.graph
        for n in self._pos:
            f = np.zeros(2)
            for nb in g.neighbors(n):
                delta = self._pos[nb] - self._pos[n]
                d = np.linalg.norm(delta) + 1e-3
                f += delta / d * (1.0 - d / 5.0) * 0.05  # spring
            f += -self._pos[n] * 0.001  # center pull
            self._vel[n] = self._vel[n] * 0.85 + f
            self._pos[n] += self._vel[n]
        self._layout_steps += 1
        if self._layout_steps > 60:
            self._timer.stop()
        self._draw()

    def _draw(self):
        self.plot.clear()
        if not self._graph: return
        pos = self._pos
        # Draw edges
        edge_colors = {
            "spectral": (212, 118, 60),
            "temporal_recurrence": (126, 182, 214),
            "ml_cluster": (155, 196, 107),
            "harmonic": (201, 162, 39),
            "modulation": (176, 112, 160),
            "cross_file": (95, 168, 168),
            "unknown": (128, 128, 128),
        }
        for e in self._graph.edges:
            if e.source_id not in pos or e.target_id not in pos: continue
            x = [pos[e.source_id][0], pos[e.target_id][0]]
            y = [pos[e.source_id][1], pos[e.target_id][1]]
            c = edge_colors.get(e.connection_type, edge_colors["unknown"])
            pen = pg.mkPen(color=c, width=max(0.5, e.weight * 2.5))
            self.plot.plot(x, y, pen=pen)
        # Draw nodes
        if pos:
            xs = [p[0] for p in pos.values()]
            ys = [p[1] for p in pos.values()]
            self.plot.plot(xs, ys, pen=None, symbol='o',
                            symbolSize=14,
                            symbolBrush=(232, 161, 76),
                            symbolPen=pg.mkPen(10, 10, 15, 200))
            # Labels
            for nid, (x, y) in pos.items():
                # Stable, compact IDs remain readable when many nodes cluster.
                label = nid
                text = pg.TextItem(label, color=(232, 224, 208), anchor=(0.5, 0))
                text.setPos(x, y - 0.6)
                self.plot.addItem(text)

    def _export(self):
        from ...export.image_exporter import ImageExporter
        if not self._graph: return
        path, _ = QFileDialog.getSaveFileName(self, "Export connection graph",
                                                "connections.png", "PNG (*.png)")
        if not path: return
        try:
            ImageExporter().pattern_graph(self._graph, path)
        except Exception as e:
            QMessageBox.critical(self, "Export failed", str(e))
