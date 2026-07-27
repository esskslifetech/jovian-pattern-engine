"""Side-by-side comparison view."""
from __future__ import annotations
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                              QLabel, QListWidget, QListWidgetItem, QGridLayout,
                              QFileDialog, QTextEdit)
from PyQt6.QtCore import Qt
import numpy as np
import pyqtgraph as pg

from ...comparison.comparator import PatternComparator
from ...core.logger import get_logger

log = get_logger("gui.comparison")


class ComparisonPanel(QWidget):
    def __init__(self, get_patterns_callable, parent=None):
        super().__init__(parent)
        self._get_patterns = get_patterns_callable
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Top: pattern selectors
        top = QHBoxLayout()
        top.addWidget(QLabel("A:"))
        self.list_a = QListWidget()
        self.list_a.setMaximumHeight(120)
        top.addWidget(self.list_a)
        top.addWidget(QLabel("B:"))
        self.list_b = QListWidget()
        self.list_b.setMaximumHeight(120)
        top.addWidget(self.list_b)
        layout.addLayout(top)
        # Compare button
        btn_row = QHBoxLayout()
        self.compare_btn = QPushButton("Compare A ↔ B")
        self.compare_btn.setObjectName("primary")
        self.compare_btn.clicked.connect(self._compare)
        btn_row.addWidget(self.compare_btn)
        self.compare_all_btn = QPushButton("Compare all pairs")
        self.compare_all_btn.clicked.connect(self._compare_all)
        btn_row.addWidget(self.compare_all_btn)
        self.export_btn = QPushButton("Export comparison view")
        self.export_btn.clicked.connect(self._export)
        btn_row.addWidget(self.export_btn)
        layout.addLayout(btn_row)
        # Results display
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(220)
        layout.addWidget(self.result_text)
        # Spectra view
        self.spec_plot = pg.PlotWidget()
        self.spec_plot.setLabel("bottom", "Spectral bin", color="#c9a227")
        self.spec_plot.setLabel("left", "Magnitude", color="#c9a227")
        self.spec_plot.setBackground("#0a0a0f")
        self.spec_plot.showGrid(x=True, y=True, alpha=0.2)
        self.spec_plot.addLegend()
        layout.addWidget(self.spec_plot, stretch=1)
        self.curve_a = self.spec_plot.plot(pen=pg.mkPen("#d4763c", width=2), name="A")
        self.curve_b = self.spec_plot.plot(pen=pg.mkPen("#7eb6d6", width=2), name="B")
        self.curve_diff = self.spec_plot.plot(pen=pg.mkPen("#c9a227", width=1), name="Δ")

    def refresh(self):
        """Reload the pattern lists from the project catalog."""
        self.list_a.clear()
        self.list_b.clear()
        for p in self._get_patterns():
            txt = f"{p.name}  [{p.emission_type}]  {p.time_start:.2f}s"
            ia = QListWidgetItem(txt); ia.setData(Qt.ItemDataRole.UserRole, p.id)
            ib = QListWidgetItem(txt); ib.setData(Qt.ItemDataRole.UserRole, p.id)
            self.list_a.addItem(ia)
            self.list_b.addItem(ib)

    def _selected(self, list_widget):
        items = list_widget.selectedItems()
        if not items: return None
        pid = items[0].data(Qt.ItemDataRole.UserRole)
        for p in self._get_patterns():
            if p.id == pid: return p
        return None

    def _compare(self):
        a = self._selected(self.list_a)
        b = self._selected(self.list_b)
        if a is None or b is None:
            self.result_text.setPlainText("Please select patterns in both lists.")
            return
        comp = PatternComparator()
        res = comp.compare(a, b)
        lines = [f"=== Comparison: {a.name} ↔ {b.name} ==="]
        for k, v in res.scores.items():
            lines.append(f"  {k:24s}: {v:+.4f}")
        lines.append(f"  {'composite':24s}: {res.composite:+.4f}")
        self.result_text.setPlainText("\n".join(lines))
        # Draw spectra
        sa = a.spectral_signature if a.spectral_signature is not None else np.zeros(64)
        sb = b.spectral_signature if b.spectral_signature is not None else np.zeros(64)
        n = max(len(sa), len(sb))
        if len(sa) != n: sa = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sa)), sa)
        if len(sb) != n: sb = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(sb)), sb)
        self.curve_a.setData(np.arange(n), sa)
        self.curve_b.setData(np.arange(n), sb)
        self.curve_diff.setData(np.arange(n), sa - sb)

    def _compare_all(self):
        patterns = self._get_patterns()
        comp = PatternComparator()
        lines = [f"=== All-pairwise comparison ({len(patterns)} patterns) ==="]
        for i, a in enumerate(patterns):
            for b in patterns[i + 1:]:
                r = comp.compare(a, b)
                lines.append(f"  {a.name} ↔ {b.name}: composite={r.composite:.3f}  "
                              f"dtw={r.scores.get('dtw', 0):.2f}  "
                              f"xcorr={r.scores.get('cross_correlation', 0):+.3f}")
        self.result_text.setPlainText("\n".join(lines))

    def _export(self):
        from ...export.image_exporter import ImageExporter
        a = self._selected(self.list_a)
        b = self._selected(self.list_b)
        if a is None or b is None: return
        path, _ = QFileDialog.getSaveFileName(self, "Export comparison", "comparison.png",
                                                "PNG (*.png)")
        if not path: return
        # Reconstruct audio segments (best-effort: zeros, since we don't store them)
        sa = a.spectral_signature if a.spectral_signature is not None else np.zeros(64)
        sb = b.spectral_signature if b.spectral_signature is not None else np.zeros(64)
        a_audio = np.zeros(int(a.duration_s * 48000))
        b_audio = np.zeros(int(b.duration_s * 48000))
        try:
            ImageExporter().comparison_view(a, b, a_audio, b_audio, 48000, 48000, path)
        except Exception as e:
            self.result_text.setPlainText(f"Export failed: {e}")
