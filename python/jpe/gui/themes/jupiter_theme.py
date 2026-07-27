"""Jupiter Observatory theme — QSS stylesheet."""

JUPITER_QSS = """
/* === Global === */
QMainWindow, QDialog, QWidget {
    background-color: #0a0a0f;
    color: #e8e0d0;
    font-family: 'Helvetica Neue', 'Segoe UI', sans-serif;
    font-size: 13px;
}

QToolTip {
    background-color: #2a2a35;
    color: #e8e0d0;
    border: 1px solid #d4763c;
    padding: 4px;
}

/* === Menus === */
QMenuBar {
    background-color: #15151f;
    color: #e8e0d0;
    border-bottom: 1px solid #2a2a35;
}
QMenuBar::item { padding: 6px 14px; background: transparent; }
QMenuBar::item:selected { background: #2a2a35; color: #d4763c; }
QMenu {
    background-color: #1a1a25;
    border: 1px solid #2a2a35;
}
QMenu::item { padding: 6px 24px; }
QMenu::item:selected { background: #d4763c; color: #0a0a0f; }

/* === Toolbars === */
QToolBar {
    background-color: #15151f;
    border-bottom: 1px solid #2a2a35;
    spacing: 4px;
    padding: 4px;
}
QToolBar QToolButton {
    background: #1a1a25;
    color: #e8e0d0;
    border: 1px solid #2a2a35;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: bold;
}
QToolBar QToolButton:hover { background: #d4763c; color: #0a0a0f; }
QToolBar QToolButton:pressed { background: #b85a1f; }

/* === Panels / Docks === */
QDockWidget {
    titlebar-close-icon: none;
    color: #c9a227;
    font-weight: bold;
}
QDockWidget::title {
    background: #15151f;
    padding: 6px;
    border-bottom: 2px solid #d4763c;
}

/* === Tab widgets === */
QTabWidget::pane {
    border: 1px solid #2a2a35;
    background: #0a0a0f;
}
QTabBar::tab {
    background: #15151f;
    color: #e8e0d0;
    padding: 8px 18px;
    border: 1px solid #2a2a35;
    border-bottom: none;
}
QTabBar::tab:selected {
    background: #0a0a0f;
    color: #d4763c;
    border-bottom: 2px solid #d4763c;
}
QTabBar::tab:hover { background: #1a1a25; color: #c9a227; }

/* === Lists / Trees === */
QListWidget, QTreeWidget, QTreeView, QTableWidget, QTableView {
    background: #0a0a0f;
    color: #e8e0d0;
    border: 1px solid #2a2a35;
    alternate-background-color: #15151f;
    gridline-color: #2a2a35;
    selection-background-color: #d4763c;
    selection-color: #0a0a0f;
}
QListWidget::item, QTreeWidget::item {
    padding: 4px 6px;
    border-bottom: 1px solid #1a1a25;
}
QListWidget::item:selected, QTreeWidget::item:selected {
    background: #d4763c;
    color: #0a0a0f;
}
QHeaderView::section {
    background: #15151f;
    color: #c9a227;
    border: 1px solid #2a2a35;
    padding: 4px;
    font-weight: bold;
}

/* === Buttons === */
QPushButton {
    background-color: #2a2a35;
    color: #e8e0d0;
    border: 1px solid #d4763c;
    border-radius: 4px;
    padding: 6px 16px;
    font-weight: bold;
}
QPushButton:hover { background-color: #d4763c; color: #0a0a0f; }
QPushButton:pressed { background-color: #b85a1f; }
QPushButton:disabled { background: #15151f; color: #555; border-color: #2a2a35; }

QPushButton#primary {
    background-color: #d4763c;
    color: #0a0a0f;
}
QPushButton#primary:hover { background-color: #e8a14c; }

/* === Sliders / Dials / Spin === */
QSlider::groove:horizontal {
    height: 6px;
    background: #2a2a35;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #d4763c;
    width: 14px; margin: -4px 0;
    border-radius: 7px;
}
QSpinBox, QDoubleSpinBox, QLineEdit, QTextEdit, QPlainTextEdit, QComboBox {
    background: #15151f;
    color: #e8e0d0;
    border: 1px solid #2a2a35;
    border-radius: 3px;
    padding: 4px;
    selection-background-color: #d4763c;
    selection-color: #0a0a0f;
}
QComboBox::drop-down { border: none; }
QComboBox QAbstractItemView {
    background: #1a1a25;
    color: #e8e0d0;
    selection-background-color: #d4763c;
    selection-color: #0a0a0f;
}

/* === Checkboxes === */
QCheckBox { color: #e8e0d0; }
QCheckBox::indicator {
    width: 16px; height: 16px;
    background: #15151f;
    border: 1px solid #2a2a35;
    border-radius: 3px;
}
QCheckBox::indicator:checked {
    background: #d4763c;
    border-color: #d4763c;
}

/* === Status bar === */
QStatusBar {
    background: #15151f;
    color: #c9a227;
    border-top: 1px solid #2a2a35;
}
QStatusBar::item { border: none; }

/* === Scroll bars === */
QScrollBar:vertical {
    background: #0a0a0f;
    width: 12px;
}
QScrollBar::handle:vertical {
    background: #2a2a35;
    border-radius: 6px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover { background: #d4763c; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QScrollBar:horizontal {
    background: #0a0a0f;
    height: 12px;
}
QScrollBar::handle:horizontal {
    background: #2a2a35;
    border-radius: 6px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover { background: #d4763c; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* === Group boxes === */
QGroupBox {
    border: 1px solid #2a2a35;
    border-radius: 4px;
    margin-top: 10px;
    color: #c9a227;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    background: #0a0a0f;
}

/* === Progress bar === */
QProgressBar {
    background: #15151f;
    color: #c9a227;
    border: 1px solid #2a2a35;
    border-radius: 3px;
    text-align: center;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #d4763c, stop:1 #c9a227);
    border-radius: 3px;
}

/* === Splitter === */
QSplitter::handle { background: #2a2a35; }
QSplitter::handle:horizontal { width: 4px; }
QSplitter::handle:vertical { height: 4px; }
"""


def apply_jupiter_theme(app) -> None:
    """Apply the Jupiter Observatory theme to a QApplication."""
    app.setStyle("Fusion")
    app.setStyleSheet(JUPITER_QSS)
