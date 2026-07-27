"""Analysis parameter dialog."""
from __future__ import annotations
from PyQt6.QtWidgets import (QDialog, QFormLayout, QSpinBox, QDoubleSpinBox,
                              QComboBox, QDialogButtonBox, QCheckBox)


class AnalysisDialog(QDialog):
    def __init__(self, parent=None, default_fft=4096, default_hop=1024,
                  default_threshold=-40.0):
        super().__init__(parent)
        self.setWindowTitle("Analysis Parameters")
        layout = QFormLayout(self)
        self.fft_size = QSpinBox()
        self.fft_size.setRange(256, 16384)
        self.fft_size.setValue(default_fft)
        self.fft_size.setSingleStep(256)
        layout.addRow("FFT size:", self.fft_size)
        self.hop_size = QSpinBox()
        self.hop_size.setRange(64, 8192)
        self.hop_size.setValue(default_hop)
        self.hop_size.setSingleStep(64)
        layout.addRow("Hop size:", self.hop_size)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(-120.0, 0.0)
        self.threshold.setValue(default_threshold)
        self.threshold.setSingleStep(1.0)
        layout.addRow("Peak threshold (dB):", self.threshold)
        self.window = QComboBox()
        self.window.addItems(["hann", "hamming", "blackman", "tukey"])
        layout.addRow("Window:", self.window)
        self.segment = QCheckBox("Auto-segment long files")
        self.segment.setChecked(True)
        layout.addRow(self.segment)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        layout.addRow(bb)

    def values(self):
        return {
            "fft_size": self.fft_size.value(),
            "hop_size": self.hop_size.value(),
            "threshold_db": self.threshold.value(),
            "window": self.window.currentText(),
            "segment": self.segment.isChecked(),
        }
