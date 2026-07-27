"""Properties inspector panel for the selected pattern."""
from __future__ import annotations
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QFormLayout, QLabel,
                              QPushButton, QHBoxLayout, QFileDialog)
from PyQt6.QtCore import Qt
import numpy as np
import pyqtgraph as pg


class PropertiesPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pattern = None
        self._audio_data = None
        self._sr = 48000
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel("(no pattern selected)")
        self.title.setStyleSheet("font-size: 16px; font-weight: bold; color: #d4763c;")
        layout.addWidget(self.title)
        form = QFormLayout()
        self.lbl_id = QLabel("-")
        self.lbl_source = QLabel("-")
        self.lbl_type = QLabel("-")
        self.lbl_time = QLabel("-")
        self.lbl_freq = QLabel("-")
        self.lbl_dur = QLabel("-")
        self.lbl_period = QLabel("-")
        self.lbl_peaks = QLabel("-")
        form.addRow("ID:", self.lbl_id)
        form.addRow("Source:", self.lbl_source)
        form.addRow("Emission type:", self.lbl_type)
        form.addRow("Time (s):", self.lbl_time)
        form.addRow("Frequency (Hz):", self.lbl_freq)
        form.addRow("Duration (s):", self.lbl_dur)
        form.addRow("Periodicity (s):", self.lbl_period)
        form.addRow("# Peaks:", self.lbl_peaks)
        layout.addLayout(form)
        # Mini spectrogram of the pattern
        self.thumb = pg.PlotWidget()
        self.thumb.setBackground("#0a0a0f")
        self.thumb.setMaximumHeight(180)
        self.thumb_img = pg.ImageItem()
        self.thumb.addItem(self.thumb_img)
        layout.addWidget(self.thumb)
        # Action buttons
        btn_row = QHBoxLayout()
        self.play_btn = QPushButton("Play segment")
        self.export_btn = QPushButton("Export as WAV")
        btn_row.addWidget(self.play_btn)
        btn_row.addWidget(self.export_btn)
        layout.addLayout(btn_row)
        layout.addStretch()
        # Connect signals
        self.play_btn.clicked.connect(self._play_pattern)
        self.export_btn.clicked.connect(self._export_pattern)

    def set_pattern(self, pattern):
        self._pattern = pattern
        if pattern is None:
            self.title.setText("(no pattern selected)")
            for lbl in (self.lbl_id, self.lbl_source, self.lbl_type, self.lbl_time,
                         self.lbl_freq, self.lbl_dur, self.lbl_period, self.lbl_peaks):
                lbl.setText("-")
            return
        self.title.setText(pattern.name)
        self.lbl_id.setText(pattern.id)
        self.lbl_source.setText(Path_short(pattern.source_file) if pattern.source_file else "(unknown)")
        self.lbl_type.setText(pattern.emission_type)
        self.lbl_time.setText(f"{pattern.time_start:.3f} – {pattern.time_end:.3f}")
        self.lbl_freq.setText(f"{pattern.freq_low:.0f} – {pattern.freq_high:.0f}")
        self.lbl_dur.setText(f"{pattern.duration_s:.3f}")
        self.lbl_period.setText(f"{pattern.periodicity:.4f}")
        self.lbl_peaks.setText(str(len(pattern.peaks)))
        # Thumb
        if pattern.thumbnail is not None and pattern.thumbnail.size > 0:
            self.thumb_img.setImage(pattern.thumbnail, autoLevels=True)
        else:
            self.thumb_img.clear()

    def set_audio_context(self, audio: np.ndarray, sr: int):
        """Set the full audio data for pattern playback."""
        self._audio_data = audio
        self._sr = sr

    def _play_pattern(self):
        """Play the selected pattern segment."""
        if self._pattern is None or self._audio_data is None:
            return
        try:
            import sounddevice as sd
            # Extract the pattern segment from the full audio
            start_sample = int(self._pattern.time_start * self._sr)
            end_sample = int(self._pattern.time_end * self._sr)
            segment = self._audio_data[start_sample:end_sample]
            if len(segment) > 0:
                sd.play(segment, self._sr)
        except ImportError:
            # sounddevice not available
            pass
        except Exception as e:
            print(f"Playback error: {e}")

    def _export_pattern(self):
        """Export the selected pattern as a WAV file."""
        if self._pattern is None or self._audio_data is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Pattern", 
                                                f"{self._pattern.id}.wav",
                                                "WAV (*.wav)")
        if not path:
            return
        try:
            import soundfile as sf
            start_sample = int(self._pattern.time_start * self._sr)
            end_sample = int(self._pattern.time_end * self._sr)
            segment = self._audio_data[start_sample:end_sample]
            if len(segment) > 0:
                sf.write(path, segment, self._sr)
        except Exception as e:
            print(f"Export error: {e}")


def Path_short(p) -> str:
    from pathlib import Path
    p = Path(p)
    return p.name if len(p.name) < 30 else f"...{p.name[-27:]}"
