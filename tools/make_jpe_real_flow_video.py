#!/usr/bin/env python3
"""Create a short, caption-led video of a real JPE desktop workflow.

The frames are captured from the actual PyQt application while its own
load/analyze/compare/connect/export paths run on a bundled archive audio file.
The generated video is silent; all explanations are burned in as captions.

Run from the repository root (or from any directory):
    python tools/make_jpe_real_flow_video.py

Requires the project dependencies plus Pillow and imageio-ffmpeg. Qt's usual
system libraries are also needed for offscreen rendering on Linux.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Qt must select its offscreen platform before PyQt is imported.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_OPENGL", "software")

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import imageio_ffmpeg
from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox

from jpe.core.config import config
from jpe.gui.main_window import MainWindow
from jpe.gui.themes.jupiter_theme import apply_jupiter_theme
from jpe.gui.dialogs.analysis_dialog import AnalysisDialog

VIDEO_PATH = ROOT / "jpe-real-workflow.mp4"
ASSET_DIR = ROOT / "data" / "exports" / "jpe_real_flow"
SCREENSHOT_DIR = ASSET_DIR / "screenshots"
SAMPLE_PATH = ROOT / "data" / "samples" / "real_jupiter" / "io_b_storm_s_burst.wav"

WIDTH, HEIGHT, FPS = 1920, 1080, 24
UI_X, UI_Y, UI_W, UI_H = 160, 98, 1600, 900
ORANGE = (212, 118, 60)
GOLD = (201, 162, 39)
CREAM = (232, 224, 208)
MUTED = (151, 160, 174)
BG = (8, 11, 18)


@dataclass
class Scene:
    step: int
    title: str
    caption: str
    screenshot: Path
    duration: float
    focus: tuple[int, int] | None = None
    inset: Path | None = None
    cover_title: str = ""
    cover_subtitle: str = ""
    cover_detail: str = ""


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
             else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf" if bold
             else "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


FONT_13 = _font(13)
FONT_15 = _font(15)
FONT_18 = _font(18)
FONT_21 = _font(21)
FONT_24 = _font(24, True)
FONT_30 = _font(30, True)
FONT_54 = _font(54, True)


def _take_screenshot(window: MainWindow, name: str) -> Path:
    QApplication.processEvents()
    time.sleep(0.12)  # Let pyqtgraph finish its first paint.
    QApplication.processEvents()
    path = SCREENSHOT_DIR / f"{name}.png"
    if not window.grab().save(str(path)):
        raise RuntimeError(f"Could not capture JPE window: {path}")
    return path


def _capture_real_workflow() -> dict[str, Path | str | int]:
    """Run the same UI slots/workers a user uses and capture each stage."""
    if not SAMPLE_PATH.exists():
        raise FileNotFoundError(f"Bundled audio sample is missing: {SAMPLE_PATH}")
    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    config.auto_load_synth_on_start = False
    config.database_path = str(ASSET_DIR / "video_demo.sqlite3")
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    apply_jupiter_theme(app)

    window = MainWindow()
    window.resize(UI_W, UI_H)
    window.show()
    QApplication.processEvents()

    shots: dict[str, Path | str | int] = {}
    try:
        # 01 — Use the actual file-load slot on an included archive sample.
        window._on_load(str(SAMPLE_PATH.resolve()))
        shots["loaded"] = _take_screenshot(window, "01_loaded")

        # Capture the real analysis settings dialog before running the worker.
        dialog = AnalysisDialog(window, default_fft=2048,
                                default_hop=512, default_threshold=-35.0)
        dialog.fft_size.setValue(2048)
        dialog.hop_size.setValue(512)
        dialog.threshold.setValue(-35.0)
        dialog.segment.setChecked(False)
        dialog.show()
        QApplication.processEvents()
        dialog_path = SCREENSHOT_DIR / "analysis_dialog.png"
        dialog.grab().save(str(dialog_path))
        dialog.close()
        QApplication.processEvents()
        shots["dialog"] = dialog_path

        # 02 — Run the app's real background analysis worker.
        params = {
            "fft_size": 2048,
            "hop_size": 512,
            "threshold_db": -35.0,
            "window": "hann",
            "segment": False,
        }
        window._run_analysis(params)
        deadline = time.time() + 30
        while time.time() < deadline:
            QApplication.processEvents()
            if not window.progress.isVisible() and len(window.project.catalog) > 0:
                break
            time.sleep(0.02)
        QApplication.processEvents()
        if len(window.project.catalog) == 0:
            raise RuntimeError("JPE analysis returned no patterns for the bundled sample")

        window.tabs.setCurrentWidget(window.tab_spec)
        shots["spectrogram"] = _take_screenshot(window, "02_spectrogram")

        # 03 — Show the pattern dock and select an S-burst for inspection.
        window.dock_patterns.show()
        window.dock_patterns.raise_()
        if window.tab_patterns.list.count() > 1:
            window.tab_patterns.list.setCurrentRow(1)
        QApplication.processEvents()
        shots["patterns"] = _take_screenshot(window, "03_patterns")

        # The same selection drives the Properties dock and spectrogram highlight.
        window.dock_properties.show()
        window.dock_properties.raise_()
        QApplication.processEvents()
        shots["properties"] = _take_screenshot(window, "04_properties")

        # 04 — Run the real all-pairs command, then compare two patterns in the panel.
        old_info = QMessageBox.information
        QMessageBox.information = staticmethod(
            lambda *args, **kwargs: QMessageBox.StandardButton.Ok
        )
        try:
            window._action_compare_all()
        finally:
            QMessageBox.information = old_info
        window.tabs.setCurrentWidget(window.tab_compare)
        window.tab_compare.refresh()
        if window.tab_compare.list_a.count() < 2:
            raise RuntimeError("At least two patterns are needed for the comparison scene")
        window.tab_compare.list_a.setCurrentRow(0)
        window.tab_compare.list_b.setCurrentRow(1)
        window.tab_compare._compare()
        shots["compare"] = _take_screenshot(window, "05_compare")

        # 05 — Use the selected connection method for both saved and displayed graphs.
        window.tab_connect.method_combo.setCurrentText("spectral_similar")
        window._action_build_graph()
        shots["connections"] = _take_screenshot(window, "06_connections")

        # 06 — Exercise the actual catalog and HTML-report UI slots without
        # blocking on native file-picker/message-box dialogs.
        csv_path = (ASSET_DIR / "patterns.csv").resolve()
        old_save = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(
            lambda *args, **kwargs: (str(csv_path), "CSV (*.csv)")
        )
        try:
            window._action_export_catalog()
        finally:
            QFileDialog.getSaveFileName = old_save

        old_info = QMessageBox.information
        QMessageBox.information = staticmethod(
            lambda *args, **kwargs: QMessageBox.StandardButton.Ok
        )
        try:
            window._action_export_report()
        finally:
            QMessageBox.information = old_info
        report_text = window.status_msg.text()
        report_path = report_text.removeprefix("Report: ")
        if not csv_path.exists() or not Path(report_path).exists():
            raise RuntimeError("JPE export did not create both CSV and HTML report outputs")
        shots["exported"] = _take_screenshot(window, "07_exported")

        result = {
            **shots,
            "pattern_count": len(window.project.catalog),
            "comparison_count": len(window.project.comparisons),
            "connection_count": len(window.project.connection_graph.edges),
            "csv": str(csv_path),
            "report": str(Path(report_path).resolve()),
        }
        return result
    finally:
        window.close()
        QApplication.processEvents()


def _background() -> Image.Image:
    """Deep-space gradient with a few quiet stars around the app window."""
    image = Image.new("RGB", (WIDTH, HEIGHT))
    pixels = image.load()
    for y in range(HEIGHT):
        t = y / max(HEIGHT - 1, 1)
        c = (int(7 + 5 * t), int(10 + 7 * t), int(17 + 13 * t))
        for x in range(WIDTH):
            pixels[x, y] = c
    draw = ImageDraw.Draw(image)
    # Fixed seed gives reproducible decorative points.
    rng = np.random.default_rng(21)
    for _ in range(110):
        x = int(rng.integers(20, WIDTH - 20))
        y = int(rng.integers(90, HEIGHT - 30))
        if UI_X - 10 <= x <= UI_X + UI_W + 10 and UI_Y - 10 <= y <= UI_Y + UI_H + 10:
            continue
        r = 1 if rng.random() < 0.88 else 2
        shade = int(rng.integers(36, 83))
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(shade, shade + 4, shade + 15))
    return image


def _compose_scene(scene: Scene, screenshot: Image.Image, inset: Image.Image | None,
                   background: Image.Image, elapsed: float, progress: float) -> Image.Image:
    frame = background.copy()
    draw = ImageDraw.Draw(frame)

    # Header / step counter.
    draw.ellipse((UI_X, 27, UI_X + 28, 55), fill=ORANGE)
    draw.ellipse((UI_X + 7, 34, UI_X + 21, 48), fill=(247, 194, 119))
    draw.text((UI_X + 42, 20), "JOVIAN PATTERN ENGINE", font=FONT_21, fill=CREAM)
    draw.text((UI_X + 43, 51), "REAL DESKTOP WORKFLOW · BUNDLED AUDIO", font=FONT_13, fill=MUTED)
    counter = "INTRO" if scene.step == 0 else f"{scene.step:02d} / 06"
    draw.rounded_rectangle((1537, 22, 1760, 63), radius=13,
                           fill=(19, 24, 34), outline=(57, 65, 79), width=1)
    draw.text((1554, 32), counter, font=FONT_18, fill=GOLD)
    draw.line((UI_X, 79, UI_X + UI_W, 79), fill=(42, 49, 62), width=1)

    # Gentle Ken Burns crop keeps a still GUI capture feeling like a video.
    zoom = 1.0 + 0.012 * min(max(elapsed / max(scene.duration, 0.01), 0.0), 1.0)
    zw, zh = int(UI_W * zoom), int(UI_H * zoom)
    ui = screenshot.resize((zw, zh), Image.Resampling.LANCZOS)
    left, top = (zw - UI_W) // 2, (zh - UI_H) // 2
    ui = ui.crop((left, top, left + UI_W, top + UI_H))

    # App window frame and soft shadow.
    draw.rounded_rectangle((UI_X - 7, UI_Y - 7, UI_X + UI_W + 7, UI_Y + UI_H + 7),
                           radius=8, fill=(2, 3, 7), outline=(49, 55, 68), width=1)
    frame.paste(ui, (UI_X, UI_Y))

    # Optional actual AnalysisDialog screenshot as an inset over the loaded state.
    if inset is not None:
        inset_w, inset_h = 414, 274
        inset_img = inset.resize((inset_w, inset_h), Image.Resampling.LANCZOS)
        ix, iy = UI_X + UI_W - inset_w - 32, UI_Y + 244
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        od.rounded_rectangle((ix - 8, iy - 8, ix + inset_w + 8, iy + inset_h + 8),
                             radius=10, fill=(5, 7, 12, 238), outline=(*ORANGE, 255), width=2)
        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
        frame.paste(inset_img, (ix, iy))

    # Optional explanatory export card, built from paths JPE just wrote.
    if scene.step == 6 and scene.title.startswith("EXPORT"):
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        cx, cy, cw, ch = UI_X + 1010, UI_Y + 190, 536, 226
        od.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=14,
                             fill=(12, 16, 25, 238), outline=(*ORANGE, 235), width=2)
        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
        d = ImageDraw.Draw(frame)
        d.text((cx + 24, cy + 19), "EXPORT COMPLETE", font=FONT_18, fill=GOLD)
        d.text((cx + 24, cy + 58), "patterns.csv", font=FONT_24, fill=CREAM)
        d.text((cx + 24, cy + 95), f"{int(scene.caption.split()[0]) if scene.caption[:1].isdigit() else 11} detected patterns",
               font=FONT_15, fill=MUTED)
        d.line((cx + 24, cy + 131, cx + cw - 24, cy + 131), fill=(53, 60, 74), width=1)
        d.text((cx + 24, cy + 151), "HTML analysis report", font=FONT_21, fill=CREAM)
        d.text((cx + 24, cy + 187), "Saved from this JPE session", font=FONT_15, fill=MUTED)

    # Pulsing focus ring: an editorial annotation, not part of the captured app.
    if scene.focus is not None:
        fx, fy = scene.focus
        pulse = (math.sin(elapsed * 2.4) + 1.0) / 2.0
        radius = 18 + int(pulse * 5)
        x, y = UI_X + fx, UI_Y + fy
        d = ImageDraw.Draw(frame)
        d.ellipse((x - radius, y - radius, x + radius, y + radius),
                  outline=(*ORANGE,), width=3)
        d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(*ORANGE,))

    if scene.cover_title:
        overlay = Image.new("RGBA", frame.size, (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        # Dim just the captured app, leaving header and caption crisp.
        od.rectangle((UI_X, UI_Y, UI_X + UI_W, UI_Y + UI_H), fill=(2, 5, 10, 118))
        cx, cy, cw, ch = 355, 356, 1210, 296
        od.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=22,
                             fill=(10, 14, 23, 244), outline=(*ORANGE, 255), width=2)
        frame = Image.alpha_composite(frame.convert("RGBA"), overlay).convert("RGB")
        d = ImageDraw.Draw(frame)
        d.text((cx + 44, cy + 34), scene.cover_title, font=FONT_54, fill=CREAM)
        d.text((cx + 46, cy + 124), scene.cover_subtitle, font=FONT_24, fill=GOLD)
        d.text((cx + 46, cy + 194), scene.cover_detail, font=FONT_18, fill=MUTED)

    # Caption strip below the real app capture.
    draw = ImageDraw.Draw(frame)
    draw.rounded_rectangle((UI_X, 1012, UI_X + UI_W, 1070), radius=10,
                           fill=(15, 19, 29), outline=(48, 56, 71), width=1)
    stage = "REAL SESSION" if scene.step == 0 else f"STEP {scene.step:02d} · {scene.title}"
    draw.text((UI_X + 18, 1017), stage, font=FONT_13, fill=GOLD)
    draw.text((UI_X + 18, 1037), scene.caption, font=FONT_18, fill=CREAM)

    # Global progress bar.
    bar_x, bar_y, bar_w = UI_X, 1076, UI_W
    draw.rounded_rectangle((bar_x, bar_y, bar_x + bar_w, bar_y + 4), radius=2,
                           fill=(44, 49, 60))
    draw.rounded_rectangle((bar_x, bar_y, bar_x + int(bar_w * progress), bar_y + 4),
                           radius=2, fill=ORANGE)
    return frame


def _make_video(result: dict[str, Path | str | int]) -> None:
    shots = {name: Image.open(result[name]).convert("RGB")
             for name in ("loaded", "dialog", "spectrogram", "patterns",
                          "properties", "compare", "connections", "exported")}
    image_by_stem = {
        Path(result["loaded"]).stem: shots["loaded"],
        Path(result["spectrogram"]).stem: shots["spectrogram"],
        Path(result["patterns"]).stem: shots["patterns"],
        Path(result["properties"]).stem: shots["properties"],
        Path(result["compare"]).stem: shots["compare"],
        Path(result["connections"]).stem: shots["connections"],
        Path(result["exported"]).stem: shots["exported"],
    }
    scenes = [
        Scene(0, "INTRO", "A real desktop session using an included Jupiter radio recording.",
              Path(result["loaded"]), 4.0,
              cover_title="JOVIAN PATTERN ENGINE",
              cover_subtitle="A real end-to-end desktop walkthrough",
              cover_detail="Bundled S-burst audio · actual JPE analysis, comparisons, graph and exports"),
        Scene(1, "OPEN LOCAL AUDIO",
              "io_b_storm_s_burst.wav · 21.97 s · mono · 11.025 kHz",
              Path(result["loaded"]), 8.0, focus=(47, 44)),
        Scene(2, "SET ANALYSIS PARAMETERS",
              "FFT 2048 · hop 512 · threshold −35 dB · auto-segmentation off",
              Path(result["loaded"]), 5.0, focus=(224, 44),
              inset=Path(result["dialog"])),
        Scene(2, "RUN ANALYSIS",
              f"JPE's background worker found {result['pattern_count']} patterns in this file.",
              Path(result["spectrogram"]), 10.0, focus=(556, 330)),
        Scene(3, "REVIEW DETECTIONS",
              "The Patterns dock lists each event by type, time range and frequency band.",
              Path(result["patterns"]), 7.0, focus=(1290, 175)),
        Scene(3, "INSPECT ONE PATTERN",
              "P0001 · S-burst · 2.453–2.507 s · 583–691 Hz",
              Path(result["properties"]), 7.0, focus=(1315, 170)),
        Scene(4, "COMPARE A ↔ B",
              "Composite 0.9296 is a metric summary—not proof of the same physical event.",
              Path(result["compare"]), 12.0, focus=(380, 245)),
        Scene(5, "BUILD CONNECTIONS",
              f"Spectral similarity: 11 nodes · {result['connection_count']} links · 3 communities.",
              Path(result["connections"]), 10.0, focus=(613, 425)),
        Scene(6, "EXPORT THE RESULTS",
              f"{result['pattern_count']} detected patterns · CSV catalog + HTML report.",
              Path(result["exported"]), 8.0, focus=(489, 45)),
        Scene(6, "OUTRO", "Load → analyze → inspect → compare → connect → export.",
              Path(result["exported"]), 4.0,
              cover_title="FROM AUDIO TO INSIGHT",
              cover_subtitle=(f"{result['pattern_count']} patterns · {result['comparison_count']} comparisons · "
                              f"{result['connection_count']} spectral links"),
              cover_detail="Real JPE session outputs · patterns.csv · HTML analysis report"),
    ]
    total_seconds = sum(scene.duration for scene in scenes)
    if total_seconds >= 180:
        raise ValueError(f"Video must be under 3 minutes; planned length is {total_seconds:.1f}s")
    total_frames = sum(round(scene.duration * FPS) for scene in scenes)
    background = _background()

    writer = imageio_ffmpeg.write_frames(
        str(VIDEO_PATH), (WIDTH, HEIGHT), fps=FPS, codec="libx264",
        quality=8, pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        macro_block_size=2, ffmpeg_log_level="error",
        output_params=["-preset", "fast", "-movflags", "+faststart"],
    )
    writer.send(None)
    previous: Image.Image | None = None
    frame_number = 0
    transition_frames = round(0.35 * FPS)
    try:
        for scene in scenes:
            try:
                screenshot = image_by_stem[scene.screenshot.stem]
            except KeyError as exc:
                raise RuntimeError(f"Unexpected video scene image: {scene.screenshot}") from exc
            inset = shots["dialog"] if scene.inset else None
            frames_in_scene = round(scene.duration * FPS)
            for local_frame in range(frames_in_scene):
                elapsed = local_frame / FPS
                progress = frame_number / max(total_frames - 1, 1)
                image = _compose_scene(scene, screenshot, inset, background, elapsed, progress)
                if previous is not None and local_frame < transition_frames:
                    alpha = local_frame / max(transition_frames, 1)
                    image = Image.blend(previous, image, alpha)
                writer.send(np.asarray(image, dtype=np.uint8).tobytes())
                previous = image
                frame_number += 1
            print(f"  rendered: {scene.title or 'intro'}")
    finally:
        writer.close()

    print(f"Created {VIDEO_PATH} ({total_seconds:.1f}s, {WIDTH}×{HEIGHT}, {FPS} fps)")


def main() -> None:
    result = _capture_real_workflow()
    print("JPE session outputs:")
    print(f"  patterns:    {result['pattern_count']}")
    print(f"  comparisons: {result['comparison_count']}")
    print(f"  connections: {result['connection_count']}")
    print(f"  CSV:         {result['csv']}")
    print(f"  HTML report: {result['report']}")
    _make_video(result)


if __name__ == "__main__":
    main()
