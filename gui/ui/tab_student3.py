"""Tab 3: Audio Analysis and Interference Detection (Student 3)."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QThreadPool, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from student_3.audio_analysis import add_interference, detect_interference, spectrum
from gui.ui.widgets import (
    AnimatedUpdater,
    AudioPlayerWidget,
    InfoPanel,
    LabeledSlider,
    MplCanvas,
    WorkerRunnable,
    build_tab_shell,
    decimate_minmax,
    report_error,
)


class TabStudent3(QWidget):
    """Audio waveform/spectrum/spectrogram analysis with cached clean spectrum and worker thread."""

    audioProcessed = pyqtSignal(object, object, int, float, float)
    importAudioRequested = pyqtSignal()

    def __init__(
        self, audio: np.ndarray, fs: int, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._clean = audio
        self._fs = fs
        self._noisy = audio
        self._request_id = 0
        self._last_spec_mode: bool | None = None

        # Cached clean data (independent of interference sliders)
        self._freqs: np.ndarray = np.array([])
        self._s_clean: np.ndarray = np.array([])
        self._t_dec: np.ndarray = np.array([])
        self._clean_dec: np.ndarray = np.array([])
        self._clean_spec_cache: tuple | None = None
        self._recompute_clean_cache()

        # Persistent artists
        self._ax1 = None
        self._ax2 = None
        self._ax3 = None
        self._ax4 = None
        self._line_clean = None
        self._line_noisy = None
        self._line_sclean = None
        self._line_snoisy = None
        self._vline_det = None

        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(40)
        self._throttle.timeout.connect(self.update_plot)

        self._build_ui()
        self._animator = AnimatedUpdater(self.canvas, duration_ms=180, parent=self)
        self.update_plot()

    def _recompute_clean_cache(self) -> None:
        self._freqs, self._s_clean = spectrum(self._clean, self._fs)
        idx_dec, self._clean_dec = decimate_minmax(self._clean, max_points=2000)
        self._t_dec = idx_dec / self._fs
        self._clean_spec_cache = None

    def _build_ui(self) -> None:
        controls = QVBoxLayout()

        self.btn_import_audio = QPushButton("Import Audio (.wav)...")
        self.btn_import_audio.clicked.connect(self.importAudioRequested.emit)
        controls.addWidget(self.btn_import_audio)

        controls.addWidget(QLabel("Interference Frequency (Hz):"))
        freq_row = QHBoxLayout()
        self.spin_freq = QDoubleSpinBox()
        self.spin_freq.setRange(10.0, max(100.0, self._fs / 2.0 - 1.0))
        self.spin_freq.setValue(50.0)
        self.spin_freq.setDecimals(1)
        self.spin_freq.setSuffix(" Hz")
        self.btn_50 = QPushButton("50 Hz")
        self.btn_60 = QPushButton("60 Hz")
        freq_row.addWidget(self.spin_freq, stretch=2)
        freq_row.addWidget(self.btn_50)
        freq_row.addWidget(self.btn_60)
        controls.addLayout(freq_row)

        self.slider_amp = LabeledSlider(
            "Interference Amplitude", 0.0, 1.0, 0.3, step=0.05, decimals=2
        )
        self.slider_xlim = LabeledSlider(
            "Spectrum X-Limit", 100, max(200, self._fs // 2), 500, step=50, decimals=0, suffix=" Hz"
        )
        self.chk_spec = QCheckBox("Spectrogram (replaces waveforms)")

        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)

        self.player_clean = AudioPlayerWidget("Clean")
        self.player_noisy = AudioPlayerWidget("Noisy")

        self.spin_freq.valueChanged.connect(self._throttle.start)
        self.btn_50.clicked.connect(lambda: self.spin_freq.setValue(50.0))
        self.btn_60.clicked.connect(lambda: self.spin_freq.setValue(60.0))
        self.slider_amp.valueChanged.connect(self._throttle.start)
        self.slider_amp.sliderReleased.connect(self._flush_update)
        self.slider_xlim.valueChanged.connect(self._on_xlim_changed)
        self.slider_xlim.sliderReleased.connect(self._on_xlim_changed)
        self.chk_spec.stateChanged.connect(self._on_spec_toggled)

        controls.addWidget(self.slider_amp)
        controls.addWidget(self.slider_xlim)
        controls.addWidget(self.chk_spec)
        controls.addSpacing(6)
        controls.addWidget(self.lbl_info)
        controls.addSpacing(6)
        controls.addWidget(self.player_clean)
        controls.addWidget(self.player_noisy)
        controls.addStretch(1)

        self.canvas = MplCanvas()
        self.info = InfoPanel()
        root, _ = build_tab_shell(controls, self.canvas, self.info)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _flush_update(self) -> None:
        self._throttle.stop()
        self.update_plot()

    def _on_xlim_changed(self) -> None:
        xlim = float(self.slider_xlim.value())
        if self._ax3 is not None and self._ax4 is not None:
            self._ax3.set_xlim(0, xlim)
            self._ax4.set_xlim(0, xlim)
            self.canvas.draw_idle()

    def _on_spec_toggled(self) -> None:
        self._last_spec_mode = None
        self.update_plot()

    def set_audio(self, audio: np.ndarray, fs: int) -> None:
        self._clean = audio
        self._fs = fs
        self._recompute_clean_cache()
        self.spin_freq.blockSignals(True)
        try:
            self.spin_freq.setRange(10.0, max(100.0, fs / 2.0 - 1.0))
        finally:
            self.spin_freq.blockSignals(False)
        self.slider_xlim.setRange(100, max(200, fs // 2))
        if self.slider_xlim.value() > fs // 2:
            self.slider_xlim.setValue(min(500, fs // 2))
        self._last_spec_mode = None
        self.update_plot()

    def set_animations_enabled(self, enabled: bool) -> None:
        self._animator.set_enabled(enabled)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.canvas.set_theme(palette)
        self._last_spec_mode = None
        self._animator.reset_state()
        self.update_plot()

    def _compute_sync(self, f_int: float, amp: float) -> dict:
        noisy = add_interference(self._clean, self._fs, f_int, amp)
        _, s_noisy = spectrum(noisy, self._fs)
        detected = detect_interference(self._s_clean, s_noisy, self._freqs)
        idx_dec, noisy_dec = decimate_minmax(noisy, max_points=2000)
        t_noisy_dec = idx_dec / self._fs
        return {
            "noisy": noisy,
            "s_noisy": s_noisy,
            "detected": detected,
            "t_noisy_dec": t_noisy_dec,
            "noisy_dec": noisy_dec,
            "f_int": f_int,
        }

    def update_plot(self) -> None:
        """Dispatch core audio computation to QThreadPool (runs synchronously on initial build)."""
        self._request_id += 1
        req_id = self._request_id
        f_int = float(self.spin_freq.value())
        amp = float(self.slider_amp.value())

        # Initial build runs synchronously so main_window & tests see populated canvas immediately
        if self._last_spec_mode is None:
            res = self._compute_sync(f_int, amp)
            self._apply_result(req_id, res)
            return

        worker = WorkerRunnable(req_id, self._compute_sync, f_int, amp)
        worker.signals.finished.connect(self._apply_result)
        worker.signals.error.connect(lambda rid, msg: self._on_worker_error(rid, msg))
        QThreadPool.globalInstance().start(worker)

    def _on_worker_error(self, req_id: int, msg: str) -> None:
        if req_id == self._request_id:
            report_error("Tab 3 worker", RuntimeError(msg), self)

    def _build_axes(self, res: dict, show_spec: bool, xlim: float) -> None:
        def _init_fig(fig) -> None:
            p = self.canvas.palette

            self._ax1 = fig.add_subplot(2, 2, 1)
            if show_spec:
                self._ax1.specgram(self._clean, Fs=self._fs, cmap="viridis")
                self._ax1.set_title("Clean Spectrogram")
                self._ax1.set_ylabel("Freq (Hz)")
                self._line_clean = None
            else:
                (self._line_clean,) = self._ax1.plot(
                    self._t_dec, self._clean_dec, color=p["accent"], linewidth=0.8
                )
                self._ax1.set_title("Clean Waveform")
                self._ax1.set_ylabel("Amplitude")
                self._ax1.set_xlim(0, max(0.01, len(self._clean) / self._fs))
                self._ax1.set_ylim(-1.1, 1.1)
            self._ax1.set_xlabel("Time (s)")
            self.canvas.style_axis(self._ax1)

            self._ax2 = fig.add_subplot(2, 2, 2)
            if show_spec:
                self._ax2.specgram(res["noisy"], Fs=self._fs, cmap="viridis")
                self._ax2.set_title("Noisy Spectrogram")
                self._ax2.set_ylabel("Freq (Hz)")
                self._line_noisy = None
            else:
                (self._line_noisy,) = self._ax2.plot(
                    res["t_noisy_dec"], res["noisy_dec"], color=p["accent2"], linewidth=0.8
                )
                self._ax2.set_title("Noisy Waveform")
                self._ax2.set_ylabel("Amplitude")
                self._ax2.set_xlim(0, max(0.01, len(self._clean) / self._fs))
                ymax = max(1.1, float(np.max(np.abs(res["noisy_dec"]))) * 1.05)
                self._ax2.set_ylim(-ymax, ymax)
            self._ax2.set_xlabel("Time (s)")
            self.canvas.style_axis(self._ax2)

            self._ax3 = fig.add_subplot(2, 2, 3)
            (self._line_sclean,) = self._ax3.plot(
                self._freqs, self._s_clean, color=p["accent"], linewidth=1.2
            )
            self._ax3.set_xlim(0, xlim)
            self._ax3.set_ylim(0, max(1.0, float(np.max(self._s_clean)) * 1.1))
            self._ax3.set_title("Clean Spectrum |X(f)|")
            self._ax3.set_xlabel("Frequency (Hz)")
            self._ax3.set_ylabel("Magnitude")
            self.canvas.style_axis(self._ax3)

            self._ax4 = fig.add_subplot(2, 2, 4)
            (self._line_snoisy,) = self._ax4.plot(
                self._freqs, res["s_noisy"], color=p["accent2"], linewidth=1.2
            )
            self._vline_det = self._ax4.axvline(
                res["detected"], color=p["accent3"], linestyle="--", linewidth=1.4,
                label=f"Detected: {res['detected']:.1f} Hz",
            )
            self._ax4.set_xlim(0, xlim)
            self._ax4.set_ylim(0, max(1.0, float(np.max(res["s_noisy"])) * 1.1))
            self._ax4.set_title("Noisy Spectrum |X_noisy(f)|")
            self._ax4.set_xlabel("Frequency (Hz)")
            self._ax4.set_ylabel("Magnitude")
            self._ax4.legend(loc="upper right", fontsize=8)
            self.canvas.style_axis(self._ax4)

        self.canvas.clear_and_plot(_init_fig)
        self._last_spec_mode = show_spec

    def _apply_result(self, req_id: int, res: dict) -> None:
        if req_id != self._request_id:
            return

        self._noisy = res["noisy"]
        detected = res["detected"]
        f_int = res["f_int"]
        xlim = float(self.slider_xlim.value())
        show_spec = self.chk_spec.isChecked()

        duration = len(self._clean) / self._fs
        self.lbl_info.setText(
            f"Fs: {self._fs} Hz\n"
            f"Nyquist: {self._fs / 2:.1f} Hz\n"
            f"Duration: {duration:.2f} s\n"
            f"Detected Interference: {detected:.1f} Hz"
        )

        self.player_clean.set_audio(self._clean, self._fs)
        self.player_noisy.set_audio(self._noisy, self._fs)
        self.audioProcessed.emit(self._clean, self._noisy, self._fs, f_int, detected)

        if self._last_spec_mode != show_spec or self._ax1 is None:
            self._build_axes(res, show_spec, xlim)
            self._animator.reset_state()
            immediate = True
        else:
            immediate = False

        if show_spec and not immediate:
            self._ax2.clear()
            self._ax2.specgram(self._noisy, Fs=self._fs, cmap="viridis")
            self._ax2.set_title("Noisy Spectrogram")
            self._ax2.set_ylabel("Freq (Hz)")
            self._ax2.set_xlabel("Time (s)")
            self.canvas.style_axis(self._ax2)

        self._ax4.set_xlim(0, xlim)
        self._ax4.set_title(f"Noisy Spectrum (detected: {detected:.1f} Hz)")

        target: dict = {
            "lines": {self._line_snoisy: res["s_noisy"]},
            "ylims": {
                self._ax4: (0.0, max(1.0, float(np.max(res["s_noisy"])) * 1.1)),
            },
            "vlines": {self._vline_det: detected},
        }
        if not show_spec and self._line_noisy is not None:
            ymax = max(1.1, float(np.max(np.abs(res["noisy_dec"]))) * 1.05)
            target["lines"][self._line_noisy] = res["noisy_dec"]
            target["ylims"][self._ax2] = (-ymax, ymax)

        self._animator.animate(target, immediate=immediate)

        self.info.setHtml(
            f"<b>Spectrum Analysis:</b> <code>S(f) = |rfft(x)|</code>, "
            f"<code>f<sub>Nyquist</sub> = f<sub>s</sub>/2 = {self._fs/2:.1f} Hz</code>.<br>"
            f"<b>Interference Detection:</b> <code>f<sub>det</sub> = argmax(S<sub>noisy</sub> - S<sub>clean</sub>)</code> "
            f"found <b>{detected:.1f} Hz</b> (injected: {f_int:.1f} Hz).<br>"
            f"In the time domain, sinusoidal hum is hidden inside the speech/signal, whereas in the "
            f"frequency domain it stands out as a sharp spike."
        )
