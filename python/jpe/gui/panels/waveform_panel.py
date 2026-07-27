"""Waveform panel."""
from __future__ import annotations
import sys
import numpy as np
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                              QPushButton, QFileDialog, QSizePolicy)
from PyQt6.QtCore import Qt, pyqtSignal, QTimer
import pyqtgraph as pg


class WaveformPanel(QWidget):
    position_clicked = pyqtSignal(float)  # seconds

    def __init__(self, parent=None):
        super().__init__(parent)
        self._audio: np.ndarray | None = None
        self._sr: int = 48000
        self._playhead_s: float = 0.0
        self._is_playing: bool = False
        self._playback_start_position: float = 0.0
        self._samples_played: int = 0
        self._playback_timer: QTimer = QTimer()
        self._playback_timer.timeout.connect(self._update_playback)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Plot
        self.plot = pg.PlotWidget()
        self.plot.setLabel("bottom", "Time (s)", color="#c9a227")
        self.plot.setLabel("left", "Amplitude", color="#c9a227")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.plot.setBackground("#0a0a0f")
        self.curve = self.plot.plot(pen=pg.mkPen(color="#d4763c", width=1))
        self.playhead = pg.InfiniteLine(angle=90, pen=pg.mkPen("#c9a227", width=2))
        self.plot.addItem(self.playhead)
        layout.addWidget(self.plot, stretch=1)
        # Transport
        ctl = QHBoxLayout()
        self.play_btn = QPushButton("▶ Play")
        self.stop_btn = QPushButton("■ Stop")
        self.position_label = QLabel("0.00 s")
        ctl.addWidget(self.play_btn)
        ctl.addWidget(self.stop_btn)
        ctl.addStretch()
        ctl.addWidget(self.position_label)
        layout.addLayout(ctl)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        # Connect clicks
        self.plot.scene().sigMouseClicked.connect(self._on_click)
        self.play_btn.clicked.connect(self._toggle_playback)
        self.stop_btn.clicked.connect(self._stop_playback)

    def set_audio(self, audio: np.ndarray, sr: int):
        self._audio = audio.astype(np.float32, copy=False) if audio is not None else None
        self._sr = sr
        if self._audio is not None and len(self._audio) > 0:
            t = np.arange(len(self._audio)) / sr
            # Downsample for display
            max_points = 4000
            if len(t) > max_points:
                step = len(t) // max_points
                t = t[::step]
                a = self._audio[::step]
            else:
                a = self._audio
            # Clip to [-1, 1] for display - sometimes the loader returns
            # int values in a wide range; we want normalized amplitude.
            a = np.clip(a, -1.0, 1.0)
            self.curve.setData(t, a)
        else:
            self.curve.clear()

    def set_playhead(self, t: float):
        self._playhead_s = t
        self.playhead.setPos(t)
        self.position_label.setText(f"{t:.2f} s")

    def _on_click(self, evt):
        if self._audio is None: return
        vb = self.plot.getViewBox()
        if vb is None: return
        scene_pos = evt.scenePos()
        if self.plot.sceneBoundingRect().contains(scene_pos):
            mouse_point = vb.mapSceneToView(scene_pos)
            self.position_clicked.emit(float(mouse_point.x()))
            self.set_playhead(float(mouse_point.x()))

    def _toggle_playback(self):
        if self._audio is None or len(self._audio) == 0:
            return
        if self._is_playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self):
        try:
            import sounddevice as sd
            if self._audio is None or len(self._audio) == 0:
                return
            # Start audio playback from current playhead position
            start_sample = int(self._playhead_s * self._sr)
            audio_segment = self._audio[start_sample:]
            if len(audio_segment) > 0:
                sd.play(audio_segment, self._sr)
                self._is_playing = True
                self.play_btn.setText("⏸ Pause")
                # Record start position for tracking
                self._playback_start_position = self._playhead_s
                import time
                self._playback_start_time = time.time()
                self._total_samples = len(audio_segment)
                # Start timer to update playhead
                self._playback_timer.start(50)
        except ImportError:
            # sounddevice not available, show message
            self.position_label.setText("Install sounddevice")
        except Exception as e:
            self.position_label.setText(f"Error: {e}")

    def _stop_playback(self):
        try:
            import sounddevice as sd
            sd.stop()
        except:
            pass
        self._is_playing = False
        self.play_btn.setText("▶ Play")
        self._playback_timer.stop()
        self.set_playhead(self._playhead_s)

    def _update_playback(self):
        if not self._is_playing:
            return
        try:
            import time
            # Estimate position based on wall-clock elapsed time
            elapsed_s = time.time() - self._playback_start_time
            # Calculate current position
            self._playhead_s = self._playback_start_position + elapsed_s
            # Check if we've reached the end of the segment
            if elapsed_s * self._sr >= self._total_samples:
                self._stop_playback()
                self.set_playhead(self._playback_start_position + (self._total_samples / self._sr))
                return
            self.set_playhead(self._playhead_s)
        except Exception as e:
            self._stop_playback()
