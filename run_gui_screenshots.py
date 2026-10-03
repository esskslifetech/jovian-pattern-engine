"""Capture clean screenshots of the JPE GUI for verification."""
import sys
import time
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "python"))

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer

from jpe.core.logger import setup_logging
from jpe.gui import MainWindow
from jpe.gui.themes.jupiter_theme import JUPITER_QSS
from jpe.audio.jovian_sources import fetch_builtin_sample

setup_logging("info")
app = QApplication(sys.argv)
app.setStyle("Fusion")
app.setStyleSheet(JUPITER_QSS)

OUT = ROOT / "data" / "exports" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)


def grab(win, name, label=""):
    QApplication.processEvents()
    time.sleep(0.3)
    pix = win.grab()
    path = OUT / f"{name}.png"
    pix.save(str(path))
    print(f"  saved {path.name}  ({pix.width()}x{pix.height()})  {label}")


print("=" * 60)
print(" JPE GUI — Clean screenshot capture")
print("=" * 60)

# Use a small, well-behaved sample
sample_path = fetch_builtin_sample("test_tones")

win = MainWindow()
win.resize(1600, 1000)
win.show()
QApplication.processEvents()
time.sleep(0.4)

# Override the auto-loaded sample with a clean one
win._on_load(str(sample_path))
QApplication.processEvents()
time.sleep(0.3)
print("\n[1] Initial state")
grab(win, "01_loaded")

# Run analysis with smaller FFT for speed
print("\n[2] Running analysis (small FFT for speed)…")
win._run_analysis({"fft_size": 1024, "hop_size": 256, "threshold_db": -45.0,
                    "segment": False})
# wait for analysis to finish
deadline = time.time() + 30
while win.progress.isVisible() and time.time() < deadline:
    QApplication.processEvents()
    time.sleep(0.2)
time.sleep(0.5)
QApplication.processEvents()
grab(win, "02_analyzed", "with pattern overlays on spectrogram")

# Spectrogram tab
win.tabs.setCurrentWidget(win.tab_spec)
QApplication.processEvents(); time.sleep(0.2)
print("\n[3] Spectrogram tab")
grab(win, "03_spectrogram")

# Patterns dock
print("\n[4] Patterns dock")
win.dock_patterns.show()
win.dock_patterns.raise_()
if win.tab_patterns.list.count() > 1:
    win.tab_patterns.list.setCurrentRow(1)
    time.sleep(0.3)
grab(win, "04_patterns")

# Compare tab — pick two interesting patterns
print("\n[5] Compare tab")
win.tabs.setCurrentWidget(win.tab_compare)
win.tab_compare.refresh()
QApplication.processEvents(); time.sleep(0.2)
if win.tab_compare.list_a.count() > 2:
    win.tab_compare.list_a.setCurrentRow(1)   # L-burst 1 (1500 Hz)
    win.tab_compare.list_b.setCurrentRow(2)   # L-burst 2 (2500 Hz)
    win.tab_compare._compare()
    time.sleep(0.5)
grab(win, "05_compare")

# Build connection graph (should be fast with ~5 patterns)
print("\n[6] Connection graph")
win.tabs.setCurrentWidget(win.tab_connect)
win.tab_connect.build()
for _ in range(10):
    QApplication.processEvents(); time.sleep(0.05)
time.sleep(0.3)
grab(win, "06_connections")

# Properties
print("\n[7] Properties + log + patterns")
win.dock_properties.show()
win.dock_log.show()
if win.tab_patterns.list.count() > 1:
    win.tab_patterns.list.setCurrentRow(1)
    time.sleep(0.3)
grab(win, "07_full")

print("\n" + "=" * 60)
print(f" Screenshots saved to {OUT}")
print("=" * 60)

win.close()
sys.exit(0)
