"""Entry point for the DSP Course Project PyQt5 GUI."""

from __future__ import annotations

import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication

# Ensure project root is on sys.path when invoked from any working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR
from gui.ui.main_window import MainWindow


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("DSP Course Project")
    window = MainWindow(assets_dir=str(DATA_DIR))
    window.show()
    return app.exec_()


if __name__ == "__main__":
    sys.exit(main())
