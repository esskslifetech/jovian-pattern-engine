"""Main application window — the JPE GUI."""
from __future__ import annotations
import sys
import os
from pathlib import Path
import numpy as np

from PyQt6.QtWidgets import (QMainWindow, QApplication, QFileDialog, QMessageBox,
                              QDockWidget, QWidget, QVBoxLayout, QTabWidget,
                              QToolBar, QStatusBar, QLabel, QProgressBar,
                              QMenuBar, QMenu, QPushButton, QHBoxLayout)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QObject
from PyQt6.QtGui import QAction, QIcon, QFont, QKeySequence

from ..core.config import config
from ..core.project import Project
from ..core.logger import get_logger, setup_logging
from ..dsp import STFT, Spectrogram, WindowType
from ..pattern.analyzer import PatternAnalyzer
from ..audio.loader import AudioLoader
from ..audio.preprocessor import Preprocessor
from ..audio.jovian_sources import fetch_builtin_sample
from ..gui.themes.jupiter_theme import apply_jupiter_theme
from ..gui.panels.file_browser_panel import FileBrowserPanel
from ..gui.panels.waveform_panel import WaveformPanel
from ..gui.panels.spectrogram_panel import SpectrogramPanel
from ..gui.panels.pattern_list_panel import PatternListPanel
from ..gui.panels.comparison_panel import ComparisonPanel
from ..gui.panels.connection_panel import ConnectionPanel
from ..gui.panels.properties_panel import PropertiesPanel
from ..gui.panels.log_panel import LogPanel
from ..gui.dialogs.analysis_dialog import AnalysisDialog

log = get_logger("gui.main")


class AnalysisWorker(QObject):
    """Background worker for analysis."""
    progress = pyqtSignal(int, str)
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, project: Project, path: str, params: dict):
        super().__init__()
        self.project = project
        self.path = path
        self.params = params

    def run(self):
        try:
            self.progress.emit(5, f"Loading {Path(self.path).name}…")
            loader = AudioLoader()
            audio, sr = loader.load(self.path)
            self.progress.emit(20, "Preprocessing…")
            pp = Preprocessor(self.params.get("target_sr", 48000))
            audio, sr = pp.process(audio, sr)
            self.progress.emit(35, "Computing STFT…")
            from ..dsp import WindowType
            wt = WindowType(self.params.get("window", "hann"))
            analyzer = PatternAnalyzer(
                fft_size=self.params.get("fft_size", 4096),
                hop_size=self.params.get("hop_size", 1024),
                window=wt,
                peak_threshold_db=self.params.get("threshold_db", -40.0),
            )
            self.progress.emit(50, "Extracting patterns…")
            if self.params.get("segment", True):
                patterns = analyzer.analyze_file(self.path)
            else:
                patterns = analyzer.analyze_segment(audio, sr)
            for p in patterns:
                p.source_file = self.path
            self.progress.emit(95, f"Found {len(patterns)} patterns")
            self.finished.emit(patterns)
        except Exception as e:
            log.exception("Analysis failed")
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """The main JPE application window."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Jovian Pattern Engine — Jupiter Pattern Explorer")
        self.resize(config.window_width, config.window_height)
        # Project state
        self.project: Project | None = None
        self.current_audio: np.ndarray | None = None
        self.current_sr: int = 48000
        self.current_path: str | None = None
        # Build UI
        self._build_project()
        self._init_ui()
        self._build_menu()
        self._build_toolbar()
        self._build_docks()
        # Auto-load a built-in sample so the app has something to show
        if config.auto_load_synth_on_start:
            self._auto_load_sample()

    # -------------------------------------------------------------- core
    def _build_project(self):
        self.project = Project(name="JPE Session")

    def _init_ui(self):
        # Central widget: tabbed workspace
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        # Status bar
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status_msg = QLabel("Ready.")
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.progress.setVisible(False)
        self.status.addWidget(self.status_msg, 1)
        self.status.addPermanentWidget(self.progress)
        # Stats label
        self.stats_label = QLabel("Backend: " + ("C++" if _backend() == "cpp" else "NumPy/SciPy"))
        self.status.addPermanentWidget(self.stats_label)

    def _build_menu(self):
        menubar = self.menuBar()
        # File
        file_m = menubar.addMenu("&File")
        a = QAction("Load audio…", self); a.setShortcut(QKeySequence("Ctrl+O"))
        a.triggered.connect(self._action_load)
        file_m.addAction(a)
        a = QAction("Fetch Jupiter sample…", self); a.setShortcut(QKeySequence("Ctrl+J"))
        a.triggered.connect(self._action_fetch_sample)
        file_m.addAction(a)
        file_m.addSeparator()
        a = QAction("Save project", self); a.setShortcut(QKeySequence("Ctrl+S"))
        a.triggered.connect(self._action_save)
        file_m.addAction(a)
        file_m.addSeparator()
        a = QAction("Exit", self); a.setShortcut(QKeySequence("Ctrl+Q"))
        a.triggered.connect(self.close)
        file_m.addAction(a)
        # Edit
        edit_m = menubar.addMenu("&Edit")
        a = QAction("Settings", self); a.triggered.connect(self._action_settings)
        edit_m.addAction(a)
        # Analyze
        an_m = menubar.addMenu("&Analyze")
        a = QAction("Run analysis…", self); a.setShortcut(QKeySequence("Ctrl+R"))
        a.triggered.connect(self._action_analyze)
        an_m.addAction(a)
        a = QAction("Quick analyze (defaults)", self)
        a.triggered.connect(lambda: self._run_analysis({}))
        an_m.addAction(a)
        # Compare
        cmp_m = menubar.addMenu("&Compare")
        a = QAction("Compare all pairs", self); a.setShortcut(QKeySequence("Ctrl+Shift+C"))
        a.triggered.connect(self._action_compare_all)
        cmp_m.addAction(a)
        a = QAction("Cluster patterns (DBSCAN)", self)
        a.triggered.connect(self._action_cluster)
        cmp_m.addAction(a)
        a = QAction("Project to 2D (t-SNE)", self)
        a.triggered.connect(self._action_project)
        cmp_m.addAction(a)
        # Connect
        con_m = menubar.addMenu("&Connect")
        a = QAction("Build connection graph…", self)
        a.triggered.connect(self._action_build_graph)
        con_m.addAction(a)
        # View
        view_m = menubar.addMenu("&View")
        for name, dock_name in [("File browser", "file"),
                                  ("Waveform", "waveform"),
                                  ("Spectrogram", "spectrogram"),
                                  ("Patterns", "patterns"),
                                  ("Properties", "properties"),
                                  ("Log", "log")]:
            d = getattr(self, f"dock_{dock_name}", None)
            if d: view_m.addAction(d.toggleViewAction())
        # Export
        exp_m = menubar.addMenu("&Export")
        a = QAction("Export current spectrogram as PNG…", self)
        a.triggered.connect(self._action_export_spectrogram)
        exp_m.addAction(a)
        a = QAction("Export catalog (CSV / JSON / HDF5)…", self)
        a.triggered.connect(self._action_export_catalog)
        exp_m.addAction(a)
        a = QAction("Export connection graph…", self)
        a.triggered.connect(self._action_export_graph)
        exp_m.addAction(a)
        a = QAction("Export MIDI (sonification)…", self)
        a.triggered.connect(self._action_export_midi)
        exp_m.addAction(a)
        a = QAction("Generate HTML report…", self)
        a.triggered.connect(self._action_export_report)
        exp_m.addAction(a)
        # Help
        help_m = menubar.addMenu("&Help")
        a = QAction("About JPE", self)
        a.triggered.connect(self._action_about)
        help_m.addAction(a)
        a = QAction("Quick start", self)
        a.triggered.connect(self._action_quickstart)
        help_m.addAction(a)

    def _build_toolbar(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        self.addToolBar(tb)
        for label, slot in [
            ("Load", self._action_load),
            ("Fetch", self._action_fetch_sample),
            ("Analyze", self._action_analyze),
            ("Compare", self._action_compare_all),
            ("Connect", self._action_build_graph),
            ("Report", self._action_export_report),
        ]:
            b = QPushButton(label)
            b.clicked.connect(slot)
            tb.addWidget(b)
        tb.addSeparator()
        for label, slot in [
            ("Theme", self._action_settings),
        ]:
            b = QPushButton(label)
            b.clicked.connect(slot)
            tb.addWidget(b)

    def _build_docks(self):
        # Left: file browser
        self.dock_file = QDockWidget("File browser", self)
        self.file_browser = FileBrowserPanel()
        self.file_browser.load_requested.connect(self._on_load)
        self.file_browser.fetch_sample_requested.connect(self._on_fetch)
        self.dock_file.setWidget(self.file_browser)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.dock_file)
        # Right: properties
        self.dock_properties = QDockWidget("Properties", self)
        self.properties = PropertiesPanel()
        self.dock_properties.setWidget(self.properties)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_properties)
        # Bottom: log
        self.dock_log = QDockWidget("Log", self)
        self.log_panel = LogPanel(self.project.db, self.project.id)
        self.dock_log.setWidget(self.log_panel)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.dock_log)
        # Center tabs
        self.tab_wave = WaveformPanel()
        self.tab_spec = SpectrogramPanel()
        self.tab_patterns = PatternListPanel()
        self.tab_compare = ComparisonPanel(lambda: self.project.catalog.all())
        self.tab_connect = ConnectionPanel(lambda: self.project.catalog.all())
        self.tabs.addTab(self.tab_wave, "Waveform")
        self.tabs.addTab(self.tab_spec, "Spectrogram")
        self.tabs.addTab(self.tab_compare, "Compare")
        self.tabs.addTab(self.tab_connect, "Connections")
        # Signals
        self.tab_wave.position_clicked.connect(self._on_position_click)
        self.tab_patterns.pattern_selected.connect(self._on_pattern_selected)
        # Side panels (Patterns / Properties placement)
        # The "Patterns" dock is a smaller side list
        self.dock_patterns = QDockWidget("Patterns", self)
        wrap = QWidget(); vl = QVBoxLayout(wrap); vl.setContentsMargins(0,0,0,0)
        vl.addWidget(self.tab_patterns)
        self.dock_patterns.setWidget(wrap)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.dock_patterns)
        self.tabifyDockWidget(self.dock_properties, self.dock_patterns)
        # Update stats
        self._update_stats()

    # -------------------------------------------------------------- actions
    def _action_load(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open audio", "data/samples",
                                                "Audio (*.wav *.flac *.ogg *.aiff *.au)")
        if path: self._on_load(path)

    def _action_fetch_sample(self):
        # Show menu of available sources
        from ..audio.jovian_sources import JOVIAN_SOURCES
        from PyQt6.QtWidgets import QInputDialog
        names = [s.name for s in JOVIAN_SOURCES] + [
            "synth:s_burst", "synth:l_burst", "synth:juno_decametric", "synth:generic"
        ]
        choice, ok = QInputDialog.getItem(self, "Fetch Jupiter sample", "Source:", names, 0, False)
        if not ok: return
        if choice.startswith("synth:"):
            self._on_load_sample(choice.split(":", 1)[1])
        else:
            self._on_fetch(choice)

    def _on_fetch(self, source_name: str):
        try:
            self.status_msg.setText(f"Fetching {source_name}…")
            QApplication.processEvents()
            # Use a short synthetic name derived from the source
            key = source_name.split()[0].lower()
            if "juno" in key: key = "juno_decametric"
            elif "voyager" in key: key = "voyager_pra"
            elif "galileo" in key: key = "galileo_pws"
            elif "jovian" in key or "decametric" in key: key = "jovian_decametric"
            else: key = "jovian_decametric"
            path = fetch_builtin_sample(key)
            self._on_load(str(path))
        except Exception as e:
            QMessageBox.critical(self, "Fetch failed", str(e))

    def _on_load_sample(self, key: str):
        try:
            from ..audio.jovian_sources import fetch_builtin_sample
            path = fetch_builtin_sample(key)
            self._on_load(str(path))
        except Exception as e:
            QMessageBox.critical(self, "Sample failed", str(e))

    def _on_load(self, path: str):
        try:
            self.status_msg.setText(f"Loading {Path(path).name}…")
            QApplication.processEvents()
            entry = self.project.add_audio_file(path)
            loader = AudioLoader()
            audio, sr = loader.load(path)
            self.current_audio = audio
            self.current_sr = sr
            self.current_path = path
            # Update panels
            self.tab_wave.set_audio(audio, sr)
            # Compute spectrogram
            self._refresh_spectrogram()
            self._refresh_pattern_list()
            self.status_msg.setText(
                f"Loaded {Path(path).name} — {entry.duration:.2f}s @ {sr}Hz"
            )
            self.log_panel.append(f"Loaded {Path(path).name} ({entry.duration:.2f}s @ {sr}Hz)")
            self.file_browser.refresh()
            self._update_stats()
        except Exception as e:
            QMessageBox.critical(self, "Load failed", str(e))

    def _refresh_spectrogram(self):
        if self.current_audio is None or len(self.current_audio) < 1024:
            return
        stft = STFT(2048, 512)
        spec = stft.compute(self.current_audio, len(self.current_audio), self.current_sr)
        spec_obj = Spectrogram(log_scale=True)
        db = spec_obj.generate(spec, self.current_sr, 512)
        self.tab_spec.set_spectrogram(db, self.current_audio, self.current_sr, 512)

    def _refresh_pattern_list(self):
        self.tab_patterns.set_patterns(self.project.catalog.all())
        self.tab_compare.refresh()

    def _on_position_click(self, t: float):
        self.status_msg.setText(f"Playhead: {t:.2f}s")

    def _on_pattern_selected(self, pid: str):
        for p in self.project.catalog.all():
            if p.id == pid:
                self.properties.set_pattern(p)
                # Pass audio context for playback
                self.properties.set_audio_context(self.current_audio, self.current_sr)
                # Highlight on spectrogram
                overlays = [(p.time_start, p.time_end, p.freq_low, p.freq_high, p.id, "#d4763c")]
                self.tab_spec.set_overlays(overlays)
                break

    def _action_analyze(self):
        if self.current_audio is None:
            QMessageBox.information(self, "No audio", "Load an audio file first.")
            return
        dlg = AnalysisDialog(self)
        if dlg.exec() != dlg.DialogCode.Accepted:
            return
        self._run_analysis(dlg.values())

    def _run_analysis(self, params: dict):
        if self.current_path is None:
            QMessageBox.information(self, "No audio", "Load an audio file first.")
            return
        # Disable, run worker
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.status_msg.setText("Analyzing…")
        self.thread = QThread()
        self.worker = AnalysisWorker(self.project, self.current_path, params)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.progress.connect(lambda v, m: (
            self.progress.setValue(v), self.status_msg.setText(m)))
        def _done(patterns):
            self.project.add_patterns(patterns)
            self._refresh_pattern_list()
            # Update spectrogram overlay
            overlays = [(p.time_start, p.time_end, p.freq_low, p.freq_high, p.id, "#d4763c")
                        for p in patterns]
            self.tab_spec.set_overlays(overlays)
            self.status_msg.setText(f"Extracted {len(patterns)} patterns")
            self.log_panel.append(f"Extracted {len(patterns)} patterns from {Path(self.current_path).name}")
            self.progress.setVisible(False)
            self._update_stats()
            self.thread.quit()
        def _failed(msg):
            self.status_msg.setText(f"Analysis failed: {msg}")
            self.progress.setVisible(False)
            self.thread.quit()
            QMessageBox.critical(self, "Analysis failed", msg)
        self.worker.finished.connect(_done)
        self.worker.error.connect(_failed)
        self.thread.start()

    def _action_compare_all(self):
        patterns = self.project.catalog.all()
        if len(patterns) < 2:
            QMessageBox.information(self, "Need more patterns", "Need at least 2 patterns to compare.")
            return
        self.status_msg.setText("Comparing all pairs…")
        QApplication.processEvents()
        m = self.project.compare_all()
        self.status_msg.setText(f"Completed {len(m.results)} comparisons")
        self.log_panel.append(f"Completed {len(m.results)} pairwise comparisons")
        # Switch to compare tab
        self.tabs.setCurrentWidget(self.tab_compare)
        # Display top 5
        top = m.top_k(5)
        text = ["=== Top 5 similar pairs ==="]
        for r in top:
            text.append(f"  {r.pattern_a_id} ↔ {r.pattern_b_id}: composite={r.composite:.3f}")
        QMessageBox.information(self, "Compare done", "\n".join(text))
        self._update_stats()

    def _action_cluster(self):
        patterns = self.project.catalog.all()
        if len(patterns) < 2: return
        from ..ml import PatternClusterer
        from ..export.image_exporter import ImageExporter
        from PyQt6.QtWidgets import QInputDialog
        methods = ["dbscan", "kmeans", "agglomerative"]
        m, ok = QInputDialog.getItem(self, "Cluster method", "Method:", methods, 0, False)
        if not ok: return
        cl = PatternClusterer().cluster(patterns, m)
        out = Path(f"data/exports/cluster_{m}.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        # Build a 2D feature matrix for visualization
        from ..ml import FeatureExtractor, DimensionalityReducer
        X = FeatureExtractor().extract_batch(patterns)
        X2 = DimensionalityReducer("pca").reduce(X, 2)
        ImageExporter().cluster_map(X2, cl.labels, out)
        self.status_msg.setText(f"Clustered into {cl.n_clusters} groups — saved to {out}")
        self.log_panel.append(f"Clustered {len(patterns)} patterns into {cl.n_clusters} groups ({m})")
        QMessageBox.information(self, "Clustering done",
                                  f"Found {cl.n_clusters} clusters.\nMap: {out}")

    def _action_project(self):
        patterns = self.project.catalog.all()
        if len(patterns) < 3: return
        from ..ml import FeatureExtractor, DimensionalityReducer
        from ..export.image_exporter import ImageExporter
        X = FeatureExtractor().extract_batch(patterns)
        X2 = DimensionalityReducer("tsne").reduce(X, 2)
        out = Path("data/exports/cluster_tsne.png")
        out.parent.mkdir(parents=True, exist_ok=True)
        ImageExporter().cluster_map(X2, np.zeros(len(patterns), dtype=int), out)
        self.status_msg.setText(f"t-SNE projection saved to {out}")
        self.log_panel.append(f"t-SNE projection of {len(patterns)} patterns -> {out}")

    def _action_build_graph(self):
        if len(self.project.catalog) < 2:
            QMessageBox.information(self, "Need more patterns", "Need at least 2 patterns.")
            return
        # Use the same selected method for the saved project graph and the
        # graph rendered in the Connections panel.
        method = self.tab_connect.method_combo.currentText()
        self.project.build_connection_graph(methods=[method])
        # Refresh connection panel
        self.tab_connect.build()
        self.tabs.setCurrentWidget(self.tab_connect)
        self.log_panel.append(
            f"Built connection graph: {len(self.project.connection_graph.nodes)} nodes, "
            f"{len(self.project.connection_graph.edges)} edges"
        )
        self._update_stats()

    # ---- export actions ----
    def _action_export_spectrogram(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export spectrogram", "spectrogram.png",
                                                "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if not path: return
        from ..export.image_exporter import ImageExporter
        # Get current spec
        stft = STFT(2048, 512)
        spec = stft.compute(self.current_audio, len(self.current_audio), self.current_sr)
        db = Spectrogram(log_scale=True).generate(spec, self.current_sr, 512)
        freq_axis = np.linspace(0, self.current_sr/2, db.shape[0])
        time_axis = np.arange(db.shape[1]) * 512 / self.current_sr
        ImageExporter().spectrogram(db, path, time_axis=time_axis, freq_axis=freq_axis)
        self.status_msg.setText(f"Exported spectrogram to {path}")
        self.log_panel.append(f"Exported spectrogram to {path}")

    def _action_export_catalog(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export catalog", "patterns.csv",
                                                "CSV (*.csv);;JSON (*.json);;HDF5 (*.h5 *.hdf5)")
        if not path: return
        from ..export.data_exporter import DataExporter
        ext = Path(path).suffix.lower()
        de = DataExporter()
        patterns = self.project.catalog.all()
        if ext == ".csv": de.to_csv(patterns, path)
        elif ext == ".json": de.to_json(patterns, path)
        elif ext in (".h5", ".hdf5"): de.to_hdf5(patterns, path)
        self.status_msg.setText(f"Exported {len(patterns)} patterns to {path}")
        self.log_panel.append(f"Exported {len(patterns)} patterns to {path}")

    def _action_export_graph(self):
        if not self.project.connection_graph:
            QMessageBox.information(self, "No graph", "Build the connection graph first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export graph", "connections.png",
                                                "PNG (*.png)")
        if not path: return
        from ..export.image_exporter import ImageExporter
        ImageExporter().pattern_graph(self.project.connection_graph, path)
        self.status_msg.setText(f"Exported graph to {path}")
        self.log_panel.append(f"Exported connection graph to {path}")

    def _action_export_midi(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export MIDI", "patterns.mid",
                                                "MIDI (*.mid *.midi)")
        if not path: return
        from ..export.midi_exporter import MIDIExporter
        MIDIExporter(path).export(self.project.catalog.all())
        self.status_msg.setText(f"Exported MIDI to {path}")
        self.log_panel.append(f"Exported MIDI to {path}")

    def _action_export_report(self):
        from ..export.report_generator import ReportGenerator
        rg = ReportGenerator()
        out = rg.generate("JPE Analysis", self.project.catalog.all(),
                          comparisons=self.project.comparisons,
                          connections=self.project.connection_graph,
                          image_paths={})
        self.status_msg.setText(f"Report: {out}")
        self.log_panel.append(f"Generated report: {out}")
        QMessageBox.information(self, "Report", f"Report saved to:\n{out}")

    def _action_save(self):
        path = QFileDialog.getExistingDirectory(self, "Choose save folder", "data/projects")
        if not path: return
        self.project.save(path)
        self.status_msg.setText(f"Project saved to {path}")
        self.log_panel.append(f"Project saved to {path}")

    def _action_settings(self):
        QMessageBox.information(self, "Settings",
            f"Theme: {config.theme}\nColormap: {config.spectrogram_colormap}\n"
            f"FFT: {config.default_fft_size}\nHop: {config.default_hop_size}\n"
            f"Peak threshold: {config.peak_threshold_db} dB")

    def _action_about(self):
        QMessageBox.about(self, "About JPE",
            "<h3>Jovian Pattern Engine v0.1</h3>"
            "<p>Pattern making / analysis / visualization / comparison for Jupiter audio.</p>"
            "<p>Backend: <b>" + _backend() + "</b></p>"
            "<p>© 2026 JPE Project</p>")

    def _action_quickstart(self):
        QMessageBox.information(self, "Quick start",
            "1. <b>Load</b> an audio file (📁 Load or 🪐 Fetch)\n"
            "2. <b>Analyze</b> the file (🔍 Analyze)\n"
            "3. Click on patterns in the list to inspect\n"
            "4. <b>Compare</b> all pairs (⚖ Compare)\n"
            "5. <b>Build</b> the connection graph (🕸 Connect)\n"
            "6. <b>Export</b> visualizations, MIDI, reports\n")

    # -------------------------------------------------------------- helpers
    def _auto_load_sample(self):
        try:
            path = fetch_builtin_sample("juno_decametric")
            self._on_load(str(path))
        except Exception as e:
            log.warning(f"Auto-load failed: {e}")

    def _update_stats(self):
        s = self.project.db.stats() if self.project and self.project.db else {}
        self.stats_label.setText(
            f"Backend: {_backend()}  |  "
            f"Patterns: {s.get('patterns', 0)}  |  "
            f"Comparisons: {s.get('comparisons', 0)}  |  "
            f"Connections: {s.get('connections', 0)}"
        )

    def closeEvent(self, ev):
        try:
            if self.project:
                self.project.close()
        except Exception:
            pass
        super().closeEvent(ev)


def _backend() -> str:
    try:
        from ..dsp import HAS_CPP_BACKEND
        return "C++" if HAS_CPP_BACKEND else "NumPy/SciPy"
    except Exception:
        return "?"
