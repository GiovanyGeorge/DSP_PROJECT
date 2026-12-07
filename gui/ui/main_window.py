"""Main application window with 6 DSP tabs, shared media state, menus, theme toggle, and status bar."""

from __future__ import annotations

import os

from PyQt5.QtWidgets import (
    QAction,
    QApplication,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QToolBar,
)

from student_3.audio_analysis import (
    add_interference,
    detect_interference,
    load_audio,
    spectrum,
    synthetic_audio,
)
from student_5.image_filtering import load_image, synthetic_image
from gui.ui.styles import DARK_MPL, DARK_QSS, LIGHT_MPL, LIGHT_QSS
from gui.ui.widgets import report_error
from gui.ui.tab_student1 import TabStudent1
from gui.ui.tab_student2 import TabStudent2
from gui.ui.tab_student3 import TabStudent3
from gui.ui.tab_student4 import TabStudent4
from gui.ui.tab_student5 import TabStudent5
from gui.ui.tab_student6 import TabStudent6


class MainWindow(QMainWindow):
    """Main window hosting the 6 DSP course project tabs."""

    def __init__(self, assets_dir: str) -> None:
        super().__init__()
        self._assets_dir = assets_dir
        self._dark_mode = True

        self.setWindowTitle("DSP Project - Signal, Audio & Image Processing")
        self.resize(1300, 850)
        self.setMinimumSize(1000, 700)

        self._load_initial_assets()
        self._build_tabs()
        self._build_menu()
        self._build_toolbar()
        self._update_status_bar()
        self._apply_theme(dark=True)

    def _load_initial_assets(self) -> None:
        audio_path = os.path.join(self._assets_dir, "audio.wav")
        try:
            self._fs, self._audio = load_audio(audio_path)
            self._audio_name = (
                "audio.wav" if os.path.exists(audio_path) else "synthetic"
            )
        except Exception as exc:
            report_error("Initial audio load", exc, self)
            self._fs, self._audio = synthetic_audio()
            self._audio_name = "synthetic (fallback)"

        img_path = os.path.join(self._assets_dir, "image.png")
        try:
            self._img = load_image(img_path)
            self._img_name = (
                "image.png" if os.path.exists(img_path) else "synthetic"
            )
        except Exception as exc:
            report_error("Initial image load", exc, self)
            self._img = synthetic_image()
            self._img_name = "synthetic (fallback)"

    def _build_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Compute initial noisy audio and detected interference for Tab 4
        noisy_init = add_interference(self._audio, self._fs, 50.0, 0.3)
        freqs, s_clean = spectrum(self._audio, self._fs)
        _, s_noisy = spectrum(noisy_init, self._fs)
        det_init = detect_interference(s_clean, s_noisy, freqs)

        self.tab1 = TabStudent1()
        self.tab2 = TabStudent2()
        self.tab3 = TabStudent3(self._audio, self._fs)
        self.tab4 = TabStudent4(noisy_init, self._fs, det_init)
        self.tab5 = TabStudent5(self._img)
        self.tab6 = TabStudent6(self._img)

        self.tab1.signalChanged.connect(self.tab2.set_signal)
        self.tab3.audioProcessed.connect(
            lambda _clean, noisy, fs, _f_int, det: self.tab4.set_data(noisy, fs, det)
        )
        self.tab3.importAudioRequested.connect(self._open_audio)
        self.tab4.importAudioRequested.connect(self._open_audio)
        self.tab5.importImageRequested.connect(self._open_image)
        self.tab6.importImageRequested.connect(self._open_image)

        self.tabs.addTab(self.tab1, "1 - DTFT")
        self.tabs.addTab(self.tab2, "2 - Convolution")
        self.tabs.addTab(self.tab3, "3 - Audio Analysis")
        self.tabs.addTab(self.tab4, "4 - Notch Filter")
        self.tabs.addTab(self.tab5, "5 - Image Filtering")
        self.tabs.addTab(self.tab6, "6 - Image Denoising")

    def _build_menu(self) -> None:
        menubar = self.menuBar()

        # File menu
        file_menu = menubar.addMenu("&File")
        act_open_audio = QAction("Open Audio...", self)
        act_open_audio.triggered.connect(self._open_audio)
        act_open_image = QAction("Open Image...", self)
        act_open_image.triggered.connect(self._open_image)
        act_save_fig = QAction("Save Current Figure...", self)
        act_save_fig.triggered.connect(self._save_current_figure)
        act_exit = QAction("Exit", self)
        act_exit.triggered.connect(self.close)

        file_menu.addAction(act_open_audio)
        file_menu.addAction(act_open_image)
        file_menu.addSeparator()
        file_menu.addAction(act_save_fig)
        file_menu.addSeparator()
        file_menu.addAction(act_exit)

        # View menu
        view_menu = menubar.addMenu("&View")
        self.act_dark = QAction("Dark Theme", self, checkable=True)
        self.act_dark.setChecked(True)
        self.act_dark.triggered.connect(self._toggle_theme)
        self.act_anim = QAction("Animations", self, checkable=True)
        self.act_anim.setChecked(True)
        self.act_anim.triggered.connect(self._toggle_animations)
        view_menu.addAction(self.act_dark)
        view_menu.addAction(self.act_anim)

        # Help menu
        help_menu = menubar.addMenu("&Help")
        act_about = QAction("About", self)
        act_about.triggered.connect(self._show_about)
        help_menu.addAction(act_about)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("Media Import", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        self.btn_toolbar_audio = QPushButton("Import Audio (.wav)...")
        self.btn_toolbar_audio.setToolTip("Load a custom WAV audio file for Tabs 3 & 4")
        self.btn_toolbar_audio.clicked.connect(self._open_audio)

        self.btn_toolbar_image = QPushButton("Import Image...")
        self.btn_toolbar_image.setToolTip("Load a custom image file (PNG/JPG/BMP/TIF) for Tabs 5 & 6")
        self.btn_toolbar_image.clicked.connect(self._open_image)

        toolbar.addWidget(self.btn_toolbar_audio)
        toolbar.addSeparator()
        toolbar.addWidget(self.btn_toolbar_image)

    def _open_audio(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Audio File", "", "WAV Files (*.wav);;All Files (*)"
        )
        if not path:
            return
        try:
            fs, audio = load_audio(path)
            self._fs, self._audio = fs, audio
            self._audio_name = os.path.basename(path)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Audio Load Error",
                f"Could not load '{os.path.basename(path)}':\n{exc}\n\n"
                "Continuing with the synthetic fallback audio.",
            )
            self._fs, self._audio = synthetic_audio()
            self._audio_name = "synthetic (fallback)"

        self.tab3.set_audio(self._audio, self._fs)
        if self.tabs.currentWidget() not in (self.tab3, self.tab4):
            self.tabs.setCurrentWidget(self.tab3)
        self._update_status_bar()

    def _open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image File",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tif);;All Files (*)",
        )
        if not path:
            return
        try:
            img = load_image(path)
            self._img = img
            self._img_name = os.path.basename(path)
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Image Load Error",
                f"Could not load '{os.path.basename(path)}':\n{exc}\n\n"
                "Continuing with the synthetic fallback image.",
            )
            self._img = synthetic_image()
            self._img_name = "synthetic (fallback)"

        self.tab5.set_image(self._img)
        self.tab6.set_image(self._img)
        if self.tabs.currentWidget() not in (self.tab5, self.tab6):
            self.tabs.setCurrentWidget(self.tab5)
        self._update_status_bar()

    def _save_current_figure(self) -> None:
        current = self.tabs.currentWidget()
        canvas = getattr(current, "canvas", None)
        if canvas is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Current Figure",
            "figure.png",
            "PNG Image (*.png);;PDF Document (*.pdf);;SVG Vector (*.svg)",
        )
        if not path:
            return
        try:
            canvas.figure.savefig(path, dpi=150, bbox_inches="tight")
        except Exception as exc:
            QMessageBox.critical(self, "Save Figure Error", str(exc))

    def _toggle_theme(self, checked: bool) -> None:
        self._apply_theme(dark=checked)

    def _toggle_animations(self, checked: bool) -> None:
        for tab in (
            self.tab1,
            self.tab2,
            self.tab3,
            self.tab4,
            self.tab5,
            self.tab6,
        ):
            tab.set_animations_enabled(checked)

    def _apply_theme(self, dark: bool) -> None:
        self._dark_mode = dark
        app = QApplication.instance()
        if app is not None:
            app.setStyleSheet(DARK_QSS if dark else LIGHT_QSS)
        palette = DARK_MPL if dark else LIGHT_MPL
        for tab in (
            self.tab1,
            self.tab2,
            self.tab3,
            self.tab4,
            self.tab5,
            self.tab6,
        ):
            tab.set_theme(palette)

    def _update_status_bar(self) -> None:
        h, w = self._img.shape
        self.statusBar().showMessage(
            f"Audio: {self._audio_name} ({self._fs} Hz, {len(self._audio)/self._fs:.2f} s)   |   "
            f"Image: {self._img_name} ({w}x{h})"
        )

    def _show_about(self) -> None:
        QMessageBox.about(
            self,
            "About DSP Course Project GUI",
            "<h3>DSP Project — Signal, Audio &amp; Image Processing</h3>"
            "<p>Interactive PyQt5 laboratory covering DTFT, convolution, "
            "audio spectrum analysis, IIR notch filtering, 2D FFT filtering, "
            "and periodic noise removal.</p>"
            "<p><b>Team Members:</b><br>"
            "• Student 1 — Signal &amp; DTFT<br>"
            "• Student 2 — Convolution &amp; Difference Equation<br>"
            "• Student 3 — Audio Analysis<br>"
            "• Student 4 — IIR Notch Filter<br>"
            "• Student 5 — 2D Image Filtering<br>"
            "• Student 6 — Periodic Noise Removal &amp; Metrics</p>"
            "<p><b>Usage:</b> Adjust sliders on the left panel of each tab to "
            "explore DSP concepts live. Use <i>File</i> to load custom WAV/image "
            "files or save figures, and <i>View</i> to toggle Dark/Light theme.</p>",
        )
