"""Log viewer panel."""
from __future__ import annotations
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
                              QPlainTextEdit, QComboBox, QLabel)
from PyQt6.QtCore import Qt, QTimer
from datetime import datetime


class LogPanel(QWidget):
    def __init__(self, db, session_id: str, parent=None):
        super().__init__(parent)
        self._db = db
        self._session_id = session_id
        self._init_ui()
        self._refresh()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        ctl = QHBoxLayout()
        ctl.addWidget(QLabel("Filter:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["All", "load", "extract", "compare", "export", "error"])
        self.filter_combo.currentTextChanged.connect(self._refresh)
        ctl.addWidget(self.filter_combo)
        ctl.addStretch()
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.clicked.connect(self._refresh)
        ctl.addWidget(self.refresh_btn)
        self.clear_btn = QPushButton("Clear view")
        self.clear_btn.clicked.connect(lambda: self.text.clear())
        ctl.addWidget(self.clear_btn)
        layout.addLayout(ctl)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setStyleSheet("font-family: 'Courier New', monospace; font-size: 12px;")
        layout.addWidget(self.text)

    def _refresh(self):
        events = self._db.get_events(self._session_id, limit=500)
        flt = self.filter_combo.currentText()
        lines = []
        for e in events:
            if flt != "All" and e["event_type"] != flt:
                continue
            lines.append(f"[{e['timestamp']}] {e['event_type']:10s} {e['description']}")
        self.text.setPlainText("\n".join(lines))

    def append(self, msg: str):
        ts = datetime.now().isoformat(timespec="seconds")
        self.text.appendPlainText(f"[{ts}] {msg}")
