"""Tab 4: Second-Order IIR Notch Filter (Student 4)."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QThreadPool, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from student_3.audio_analysis import spectrum
from student_4.audio_filtering import (
    apply_notch,
    design_notch,
    freq_response,
    pole_zero,
    save_wav,
)
from gui.ui.widgets import (
    AnimatedUpdater,
    AudioPlayerWidget,
    InfoPanel,
    LabeledSlider,
    MplCanvas,
    WorkerRunnable,
    build_tab_shell,
    report_error,
)


class TabStudent4(QWidget):
    """Second-order IIR notch filter with cached noisy spectrum, persistent artists, and worker thread."""

    importAudioRequested = pyqtSignal()

    def __init__(
        self,
        noisy: np.ndarray,
        fs: int,
        detected_hz: float = 50.0,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._noisy = noisy
        self._filtered = noisy
        self._fs = fs
        self._detected_hz = detected_hz
        self._request_id = 0
        self._initialized = False

        # Cached noisy spectrum (does not change with r or notch frequency)
        self._freqs, self._s_noisy = spectrum(self._noisy, self._fs)

        # Persistent artists
        self._ax1 = None
        self._ax2 = None
        self._ax3 = None
        self._ax4 = None
        self._line_noisy = None
        self._line_filt = None
        self._line_resp = None
        self._vline_resp = None
        self._scatter_zeros = None
        self._scatter_poles = None

        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(40)
        self._throttle.timeout.connect(self.update_plot)

        self._build_ui()
        self._animator = AnimatedUpdater(self.canvas, duration_ms=180, parent=self)
        self.update_plot()

    def _build_ui(self) -> None:
        controls = QVBoxLayout()

        self.btn_import_audio = QPushButton("Import Audio (.wav)...")
        self.btn_import_audio.clicked.connect(self.importAudioRequested.emit)
        controls.addWidget(self.btn_import_audio)

        controls.addWidget(QLabel("Notch Frequency (Hz):"))
        freq_row = QHBoxLayout()
        self.spin_freq = QDoubleSpinBox()
        self.spin_freq.setRange(1.0, max(100.0, self._fs / 2.0 - 1.0))
        self.spin_freq.setValue(self._detected_hz)
        self.spin_freq.setDecimals(1)
        self.spin_freq.setSuffix(" Hz")
        self.btn_auto = QPushButton("Auto")
        self.btn_auto.setToolTip("Set notch frequency to detected interference")
        freq_row.addWidget(self.spin_freq, stretch=2)
        freq_row.addWidget(self.btn_auto)
        controls.addLayout(freq_row)

        self.slider_r = LabeledSlider(
            "Pole radius r", 0.80, 0.999, 0.98, step=0.001, decimals=3
        )

        controls.addWidget(self.slider_r)
        controls.addWidget(QLabel("Filter Coefficients (b, a):"))
        self.txt_coeffs = QPlainTextEdit()
        self.txt_coeffs.setReadOnly(True)
        self.txt_coeffs.setMaximumHeight(75)
        controls.addWidget(self.txt_coeffs)

        self.player_noisy = AudioPlayerWidget("Noisy")
        self.player_filt = AudioPlayerWidget("Filtered")
        controls.addWidget(self.player_noisy)
        controls.addWidget(self.player_filt)

        save_row = QHBoxLayout()
        self.btn_save_filt = QPushButton("Save filtered.wav")
        self.btn_save_noisy = QPushButton("Save noisy.wav")
        save_row.addWidget(self.btn_save_filt)
        save_row.addWidget(self.btn_save_noisy)
        controls.addLayout(save_row)
        controls.addStretch(1)

        self.spin_freq.valueChanged.connect(self._throttle.start)
        self.slider_r.valueChanged.connect(self._throttle.start)
        self.slider_r.sliderReleased.connect(self._flush_update)
        self.btn_auto.clicked.connect(self._on_auto)
        self.btn_save_filt.clicked.connect(lambda: self._save_audio(self._filtered, "filtered.wav"))
        self.btn_save_noisy.clicked.connect(lambda: self._save_audio(self._noisy, "noisy.wav"))

        self.canvas = MplCanvas()
        self.info = InfoPanel()
        root, _ = build_tab_shell(controls, self.canvas, self.info)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _flush_update(self) -> None:
        self._throttle.stop()
        self.update_plot()

    def set_data(
        self, noisy: np.ndarray, fs: int, detected_hz: float
    ) -> None:
        self._noisy = noisy
        self._fs = fs
        self._detected_hz = detected_hz
        self._freqs, self._s_noisy = spectrum(self._noisy, self._fs)
        self.spin_freq.blockSignals(True)
        try:
            self.spin_freq.setRange(1.0, max(100.0, fs / 2.0 - 1.0))
            self.spin_freq.setValue(min(max(detected_hz, 1.0), fs / 2.0 - 1.0))
        finally:
            self.spin_freq.blockSignals(False)
        self._initialized = False
        self.update_plot()

    def _on_auto(self) -> None:
        self.spin_freq.setValue(
            min(max(self._detected_hz, 1.0), self._fs / 2.0 - 1.0)
        )

    def _save_audio(self, sig: np.ndarray, default_name: str) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save WAV File", default_name, "WAV Files (*.wav)"
        )
        if not path:
            return
        try:
            save_wav(path, self._fs, sig)
        except Exception as exc:
            report_error("Save WAV", exc, self)
            QMessageBox.critical(self, "Save Error", f"Failed to save WAV:\n{exc}")

    def set_animations_enabled(self, enabled: bool) -> None:
        self._animator.set_enabled(enabled)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.canvas.set_theme(palette)
        self._initialized = False
        self._animator.reset_state()
        self.update_plot()

    def _compute_sync(self, f_notch: float, r: float) -> dict:
        b, a = design_notch(f_notch, self._fs, r)
        filtered = apply_notch(self._noisy, b, a)
        _, s_filt = spectrum(filtered, self._fs)
        f_resp, mag_db = freq_response(b, a, self._fs)
        zeros, poles = pole_zero(b, a)
        return {
            "f_notch": f_notch,
            "r": r,
            "b": b,
            "a": a,
            "filtered": filtered,
            "s_filt": s_filt,
            "f_resp": f_resp,
            "mag_db": mag_db,
            "zeros": zeros,
            "poles": poles,
        }

    def update_plot(self) -> None:
        self._request_id += 1
        req_id = self._request_id
        f_notch = float(self.spin_freq.value())
        r = float(self.slider_r.value())

        if not self._initialized:
            res = self._compute_sync(f_notch, r)
            self._apply_result(req_id, res)
            return

        worker = WorkerRunnable(req_id, self._compute_sync, f_notch, r)
        worker.signals.finished.connect(self._apply_result)
        worker.signals.error.connect(lambda rid, msg: self._on_worker_error(rid, msg))
        QThreadPool.globalInstance().start(worker)

    def _on_worker_error(self, req_id: int, msg: str) -> None:
        if req_id == self._request_id:
            report_error("Tab 4 worker", RuntimeError(msg), self)

    def _build_axes(self, res: dict, xlim: float) -> None:
        def _init_fig(fig) -> None:
            p = self.canvas.palette

            self._ax1 = fig.add_subplot(2, 2, 1)
            (self._line_noisy,) = self._ax1.plot(
                self._freqs, self._s_noisy, color=p["accent2"], linewidth=1.1
            )
            self._ax1.set_xlim(0, xlim)
            self._ax1.set_ylim(0, max(1.0, float(np.max(self._s_noisy)) * 1.1))
            self._ax1.set_title("Spectrum Before Notch")
            self._ax1.set_xlabel("Frequency (Hz)")
            self._ax1.set_ylabel("Magnitude")
            self.canvas.style_axis(self._ax1)

            self._ax2 = fig.add_subplot(2, 2, 2)
            (self._line_filt,) = self._ax2.plot(
                self._freqs, res["s_filt"], color=p["accent3"], linewidth=1.1
            )
            self._ax2.set_xlim(0, xlim)
            self._ax2.set_ylim(0, max(1.0, float(np.max(res["s_filt"])) * 1.1))
            self._ax2.set_title("Spectrum After Notch")
            self._ax2.set_xlabel("Frequency (Hz)")
            self._ax2.set_ylabel("Magnitude")
            self.canvas.style_axis(self._ax2)

            self._ax3 = fig.add_subplot(2, 2, 3)
            (self._line_resp,) = self._ax3.plot(
                res["f_resp"], res["mag_db"], color=p["accent"], linewidth=1.3
            )
            self._vline_resp = self._ax3.axvline(
                res["f_notch"], color=p["warn"], linestyle="--", alpha=0.8
            )
            self._ax3.set_xlim(0, xlim)
            self._ax3.set_ylim(-60, 5)
            self._ax3.set_title(f"Filter Magnitude Response |H(f)| (r = {res['r']:.3f})")
            self._ax3.set_xlabel("Frequency (Hz)")
            self._ax3.set_ylabel("Magnitude (dB)")
            self.canvas.style_axis(self._ax3)

            self._ax4 = fig.add_subplot(2, 2, 4)
            theta = np.linspace(0, 2 * np.pi, 256)
            self._ax4.plot(np.cos(theta), np.sin(theta), "--", color=p["grid"], linewidth=1.2)
            self._ax4.axhline(0, color=p["grid"], linewidth=0.7)
            self._ax4.axvline(0, color=p["grid"], linewidth=0.7)
            zeros, poles = res["zeros"], res["poles"]
            self._scatter_zeros = self._ax4.scatter(
                zeros.real, zeros.imag, s=80, facecolors="none",
                edgecolors=p["accent3"], linewidths=2, label="Zeros"
            )
            self._scatter_poles = self._ax4.scatter(
                poles.real, poles.imag, s=80, marker="x",
                color=p["accent2"], linewidths=2, label="Poles"
            )
            self._ax4.set_aspect("equal", adjustable="box")
            self._ax4.set_xlim(-1.25, 1.25)
            self._ax4.set_ylim(-1.25, 1.25)
            self._ax4.set_title("Pole-Zero Plot (z-plane)")
            self._ax4.set_xlabel("Re(z)")
            self._ax4.set_ylabel("Im(z)")
            self._ax4.legend(loc="upper right", fontsize=8)
            self.canvas.style_axis(self._ax4)

        self.canvas.clear_and_plot(_init_fig)
        self._initialized = True

    def _apply_result(self, req_id: int, res: dict) -> None:
        if req_id != self._request_id:
            return

        f_notch = res["f_notch"]
        r = res["r"]
        b, a = res["b"], res["a"]
        self._filtered = res["filtered"]

        self.txt_coeffs.setPlainText(
            f"b = {np.round(b, 5).tolist()}\n"
            f"a = {np.round(a, 5).tolist()}"
        )
        self.player_noisy.set_audio(self._noisy, self._fs)
        self.player_filt.set_audio(self._filtered, self._fs)

        xlim = min(500.0, self._fs / 2.0)
        if f_notch > xlim * 0.8:
            xlim = min(self._fs / 2.0, f_notch * 1.5)

        if not self._initialized or self._ax1 is None:
            self._build_axes(res, xlim)
            self._animator.reset_state()
            immediate = True
        else:
            immediate = False

        self._ax1.set_xlim(0, xlim)
        self._ax2.set_xlim(0, xlim)
        self._ax3.set_xlim(0, xlim)
        self._ax3.set_title(f"Filter Magnitude Response |H(f)| (r = {r:.3f})")

        zeros, poles = res["zeros"], res["poles"]
        target = {
            "lines": {
                self._line_filt: res["s_filt"],
                self._line_resp: res["mag_db"],
            },
            "ylims": {
                self._ax2: (0.0, max(1.0, float(np.max(res["s_filt"])) * 1.1)),
            },
            "vlines": {self._vline_resp: f_notch},
            "scatters": {
                self._scatter_zeros: np.column_stack([zeros.real, zeros.imag]),
                self._scatter_poles: np.column_stack([poles.real, poles.imag]),
            },
        }
        self._animator.animate(target, immediate=immediate)

        w0 = 2.0 * np.pi * f_notch / self._fs
        bw_hz = (1.0 - r) * self._fs / np.pi
        self.info.setHtml(
            f"<b>Transfer Function:</b> <code>H(z) = (1 - 2cos(ω<sub>0</sub>)z<sup>-1</sup> + z<sup>-2</sup>) / "
            f"(1 - 2r·cos(ω<sub>0</sub>)z<sup>-1</sup> + r<sup>2</sup>z<sup>-2</sup>)</code>, "
            f"ω<sub>0</sub> = {w0:.4f} rad/sample.<br>"
            f"<b>Zeros on unit circle (|z|=1):</b> Force <code>H(e<sup>jω0</sup>) = 0</code>, completely cancelling {f_notch:.1f} Hz.<br>"
            f"<b>Poles at radius r = {r:.3f}:</b> Sit just inside the unit circle at the same angle ±ω<sub>0</sub>, "
            f"pulling the gain back to 0 dB away from the notch. Moving <code>r → 1</code> narrows the "
            f"3-dB bandwidth (currently ≈ <b>{bw_hz:.1f} Hz</b>)."
        )
