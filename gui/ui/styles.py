"""Dark and light QSS themes and matching Matplotlib color palettes."""

from __future__ import annotations

DARK_MPL = {
    "fig_bg": "#181825",
    "ax_bg": "#1e1e2e",
    "fg": "#cdd6f4",
    "grid": "#313244",
    "accent": "#89b4fa",
    "accent2": "#f38ba8",
    "accent3": "#a6e3a1",
    "warn": "#fab387",
}

LIGHT_MPL = {
    "fig_bg": "#f5f7fa",
    "ax_bg": "#ffffff",
    "fg": "#1e293b",
    "grid": "#cbd5e1",
    "accent": "#2563eb",
    "accent2": "#dc2626",
    "accent3": "#16a34a",
    "warn": "#d97706",
}

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #1e1e2e;
    color: #cdd6f4;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
}
QMenuBar {
    background-color: #181825;
    color: #cdd6f4;
    border-bottom: 1px solid #313244;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #313244;
}
QMenu {
    background-color: #1e1e2e;
    color: #cdd6f4;
    border: 1px solid #45475a;
}
QTabWidget::pane {
    border: 1px solid #313244;
    background-color: #1e1e2e;
}
QTabBar::tab {
    background-color: #181825;
    color: #a6adc8;
    padding: 8px 14px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #313244;
    border-bottom: none;
}
QTabBar::tab:selected {
    background-color: #1e1e2e;
    color: #89b4fa;
    font-weight: bold;
    border-bottom: 2px solid #89b4fa;
}
QTabBar::tab:hover:!selected {
    background-color: #252536;
    color: #cdd6f4;
}
QGroupBox {
    border: 1px solid #313244;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: bold;
    color: #89b4fa;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #313244;
    color: #cdd6f4;
    border: 1px solid #45475a;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #45475a;
    border-color: #89b4fa;
}
QPushButton:pressed {
    background-color: #585b70;
}
QPushButton:disabled {
    background-color: #252536;
    color: #6c7086;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #313244;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #89b4fa;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:disabled {
    background: #585b70;
}
QSpinBox, QDoubleSpinBox, QTextBrowser, QPlainTextEdit, QTableWidget {
    background-color: #181825;
    color: #cdd6f4;
    border: 1px solid #313244;
    border-radius: 4px;
    padding: 4px;
}
QHeaderView::section {
    background-color: #252536;
    color: #cdd6f4;
    border: 1px solid #313244;
    padding: 4px;
}
QSplitter::handle {
    background-color: #313244;
}
QStatusBar {
    background-color: #181825;
    color: #a6adc8;
    border-top: 1px solid #313244;
}
"""

LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #f5f7fa;
    color: #1e293b;
    font-family: "Segoe UI", Arial, sans-serif;
    font-size: 10pt;
}
QMenuBar {
    background-color: #e2e8f0;
    color: #1e293b;
    border-bottom: 1px solid #cbd5e1;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #cbd5e1;
}
QMenu {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
}
QTabWidget::pane {
    border: 1px solid #cbd5e1;
    background-color: #f5f7fa;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #475569;
    padding: 8px 14px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    border: 1px solid #cbd5e1;
    border-bottom: none;
}
QTabBar::tab:selected {
    background-color: #f5f7fa;
    color: #2563eb;
    font-weight: bold;
    border-bottom: 2px solid #2563eb;
}
QTabBar::tab:hover:!selected {
    background-color: #f1f5f9;
    color: #1e293b;
}
QGroupBox {
    border: 1px solid #cbd5e1;
    border-radius: 6px;
    margin-top: 12px;
    padding-top: 10px;
    font-weight: bold;
    color: #2563eb;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 5px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #e2e8f0;
    border-color: #2563eb;
}
QPushButton:pressed {
    background-color: #cbd5e1;
}
QPushButton:disabled {
    background-color: #f1f5f9;
    color: #94a3b8;
}
QSlider::groove:horizontal {
    height: 6px;
    background: #cbd5e1;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #2563eb;
    width: 14px;
    height: 14px;
    margin: -4px 0;
    border-radius: 7px;
}
QSlider::handle:horizontal:disabled {
    background: #94a3b8;
}
QSpinBox, QDoubleSpinBox, QTextBrowser, QPlainTextEdit, QTableWidget {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 4px;
    padding: 4px;
}
QHeaderView::section {
    background-color: #e2e8f0;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    padding: 4px;
}
QSplitter::handle {
    background-color: #cbd5e1;
}
QStatusBar {
    background-color: #e2e8f0;
    color: #475569;
    border-top: 1px solid #cbd5e1;
}
"""
