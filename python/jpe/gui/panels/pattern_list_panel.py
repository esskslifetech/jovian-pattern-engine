"""Pattern list panel."""
from __future__ import annotations
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                              QListWidget, QListWidgetItem, QLabel, QFileDialog)
from PyQt6.QtCore import Qt, pyqtSignal


class PatternListPanel(QWidget):
    pattern_selected = pyqtSignal(str)  # pattern id

    def __init__(self, parent=None):
        super().__init__(parent)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        # Header
        hdr = QHBoxLayout()
        hdr.addWidget(QLabel("Detected Patterns"))
        hdr.addStretch()
        self.count_label = QLabel("0")
        hdr.addWidget(self.count_label)
        layout.addLayout(hdr)
        # List
        self.list = QListWidget()
        self.list.itemSelectionChanged.connect(self._on_select)
        self.list.itemDoubleClicked.connect(lambda i: self.pattern_selected.emit(i.data(Qt.ItemDataRole.UserRole)))
        layout.addWidget(self.list)
        # Buttons
        btns = QHBoxLayout()
        self.export_btn = QPushButton("Export catalog")
        self.clear_btn = QPushButton("Clear")
        btns.addWidget(self.export_btn)
        btns.addWidget(self.clear_btn)
        layout.addLayout(btns)
        self.clear_btn.clicked.connect(lambda: self.set_patterns([]))

    def set_patterns(self, patterns: list):
        self.list.clear()
        for p in patterns:
            item = QListWidgetItem(
                f"{p.name}  [{p.emission_type}]  "
                f"{p.time_start:.2f}-{p.time_end:.2f}s "
                f"@ {p.freq_low:.0f}-{p.freq_high:.0f}Hz"
            )
            item.setData(Qt.ItemDataRole.UserRole, p.id)
            self.list.addItem(item)
        self.count_label.setText(str(len(patterns)))

    def _on_select(self):
        items = self.list.selectedItems()
        if items:
            self.pattern_selected.emit(items[0].data(Qt.ItemDataRole.UserRole))
