"""File browser / source panel."""
from __future__ import annotations
from pathlib import Path
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                              QTreeWidget, QTreeWidgetItem, QLabel, QFileDialog)
from PyQt6.QtCore import Qt, pyqtSignal

from ...audio.jovian_sources import JOVIAN_SOURCES
from ...core.logger import get_logger

log = get_logger("gui.file_browser")


class FileBrowserPanel(QWidget):
    load_requested = pyqtSignal(str)  # path
    fetch_sample_requested = pyqtSignal(str)  # source name

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Header
        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("Audio Sources"))
        layout.addLayout(hdr)
        # Tree
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Source", "Mission", "Format"])
        self.tree.setColumnWidth(0, 220)
        self._populate()
        layout.addWidget(self.tree)
        # Buttons
        btn_row = QHBoxLayout()
        self.load_btn = QPushButton("Load…")
        self.load_btn.clicked.connect(self._browse)
        self.fetch_btn = QPushButton("Fetch sample")
        self.fetch_btn.setObjectName("primary")
        self.fetch_btn.clicked.connect(self._fetch)
        btn_row.addWidget(self.load_btn)
        btn_row.addWidget(self.fetch_btn)
        layout.addLayout(btn_row)

    def _populate(self):
        self.tree.clear()
        # Jupiter sources (built-in)
        root = QTreeWidgetItem(["Jupiter sources", "", ""])
        root.setExpanded(True)
        for src in JOVIAN_SOURCES:
            child = QTreeWidgetItem([src.name, src.mission, src.file_format])
            child.setData(0, Qt.ItemDataRole.UserRole, ("source", src.name))
            root.addChild(child)
        self.tree.addTopLevelItem(root)
        # Local samples dir
        local = QTreeWidgetItem(["Local samples", "", ""])
        local.setExpanded(True)
        samples_dir = Path("data/samples")
        if samples_dir.exists():
            for wav in sorted(samples_dir.glob("*.wav")):
                child = QTreeWidgetItem([wav.name, "local", "wav"])
                child.setData(0, Qt.ItemDataRole.UserRole, ("local", str(wav)))
                local.addChild(child)
        self.tree.addTopLevelItem(local)

    def refresh(self):
        self._populate()

    def _selected(self):
        items = self.tree.selectedItems()
        if not items: return None
        return items[0].data(0, Qt.ItemDataRole.UserRole)

    def _browse(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open audio file", "data/samples",
                                                "Audio (*.wav *.flac *.ogg *.aiff *.au)")
        if path:
            self.load_requested.emit(path)

    def _fetch(self):
        sel = self._selected()
        if sel is None: return
        if sel[0] == "source":
            self.fetch_sample_requested.emit(sel[1])
        elif sel[0] == "local":
            self.load_requested.emit(sel[1])
