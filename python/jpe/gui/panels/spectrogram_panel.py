"""Spectrogram panel using pyqtgraph for high-performance rendering."""
from __future__ import annotations
import numpy as np
from pathlib import Path

from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                              QComboBox, QPushButton, QSizePolicy, QFileDialog)
from PyQt6.QtCore import Qt, pyqtSignal

import pyqtgraph as pg

# Register Jupiter colormap with pyqtgraph
try:
    from matplotlib.colors import LinearSegmentedColormap
    jupiter_cmap = LinearSegmentedColormap.from_list("jupiter", [
        (0.00, "#1a0e08"),
        (0.15, "#3a1e0e"),
        (0.35, "#8c3a16"),
        (0.55, "#d4763c"),
        (0.75, "#e8a14c"),
        (0.90, "#f3d5a0"),
        (1.00, "#fff2d6"),
    ])
    pos = np.linspace(0, 1, jupiter_cmap.N)
    rgba = jupiter_cmap(pos)
    pg_colormap = pg.ColorMap(pos, rgba)
except Exception:
    pg_colormap = None


class SpectrogramPanel(QWidget):
    """Interactive spectrogram view with colormap and overlay options."""

    pattern_selected = pyqtSignal(str)  # emits pattern id when clicked

    def __init__(self, parent=None):
        super().__init__(parent)
        self._spec_data: np.ndarray | None = None
        self._audio_data: np.ndarray | None = None
        self._sample_rate: int = 48000
        self._hop_size: int = 512
        self._overlays: list = []  # (start_s, end_s, freq_low, freq_high, pattern_id, color)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Control row
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Colormap:"))
        self.cmap_combo = QComboBox()
        for name in ("jupiter", "viridis", "magma", "inferno", "plasma"):
            self.cmap_combo.addItem(name)
        self.cmap_combo.currentTextChanged.connect(self._update)
        ctl.addWidget(self.cmap_combo)
        ctl.addStretch()
        self.export_btn = QPushButton("Export PNG")
        self.export_btn.clicked.connect(self.export_png)
        ctl.addWidget(self.export_btn)
        layout.addLayout(ctl)
        # Image plot
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time (s)", color="#c9a227")
        self.plot.setLabel("left", "Frequency (Hz)", color="#c9a227")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setBackground("#0a0a0f")
        self.img = pg.ImageItem()
        self.plot.addItem(self.img)
        layout.addWidget(self.plot, stretch=1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # Set default colormap
        self._set_colormap("jupiter")

    def _set_colormap(self, name: str):
        try:
            if name == "jupiter" and pg_colormap is not None:
                self.img.setColorMap(pg_colormap)
            else:
                cmap = pg.colormap.get(name, source="matplotlib") if hasattr(pg.colormap, "get") else None
                if cmap is not None:
                    self.img.setColorMap(cmap)
        except Exception:
            pass

    def set_spectrogram(self, spec: np.ndarray, audio: np.ndarray | None,
                         sample_rate: int, hop_size: int = 512):
        """Set a new spectrogram (rows=freq, cols=time, normalized 0..1)."""
        self._spec_data = spec
        self._audio_data = audio
        self._sample_rate = sample_rate
        self._hop_size = hop_size
        self._update()

    def _update(self):
        if self._spec_data is None:
            return
        self._set_colormap(self.cmap_combo.currentText())
        # Transpose because pyqtgraph ImageItem wants (X, Y)
        # We display: time along x, frequency along y
        img = self._spec_data.astype(np.float32)
        # aspect auto, origin at bottom
        n_freqs, n_times = img.shape
        # Scale: time (s) = frame * hop / sr; freq (Hz) = bin * sr/2 / n_freqs
        x_scale = self._hop_size / self._sample_rate
        y_scale = self._sample_rate / 2.0 / n_freqs
        tr = pg.QtGui.QTransform()  # type: ignore
        tr.scale(x_scale, y_scale)
        self.img.setTransform(tr)
        self.img.setImage(img, autoLevels=True)
        # Draw overlays
        self._draw_overlays()

    def _draw_overlays(self):
        # Clear previous overlay items
        for item in getattr(self, "_overlay_items", []):
            self.plot.removeItem(item)
        self._overlay_items = []
        for s, e, fl, fh, pid, color in self._overlays:
            if self._spec_data is None: continue
            n_freqs = self._spec_data.shape[0]
            rect = pg.QtWidgets.QGraphicsRectItem(s, fl, max(e - s, 1e-3), max(fh - fl, 1.0))
            from PyQt6.QtGui import QColor, QPen
            qc = QColor(color)
            qc.setAlpha(60)
            rect.setBrush(qc)
            qc2 = QColor(color); qc2.setAlpha(200)
            rect.setPen(QPen(qc2, 1))
            self.plot.addItem(rect)
            self._overlay_items.append(rect)
            # Add label
            text = pg.TextItem(pid, color=color, anchor=(0, 0))
            text.setPos(s, fh)
            self.plot.addItem(text)
            self._overlay_items.append(text)

    def set_overlays(self, overlays: list):
        """overlays: list of (start_s, end_s, freq_low, freq_high, pattern_id, color)"""
        self._overlays = overlays
        self._draw_overlays()

    def export_png(self):
        if self._spec_data is None: return
        from pyqtgraph.exporters import ImageExporter as PgExporter
        path, _ = QFileDialog.getSaveFileName(self, "Export Spectrogram", "spectrogram.png",
                                                "PNG (*.png);;SVG (*.svg)")
        if not path: return
        try:
            exporter = PgExporter(self.plot)
            exporter.parameters()["width"] = 1600
            exporter.export(path)
        except Exception as e:
            print(f"Export failed: {e}")
