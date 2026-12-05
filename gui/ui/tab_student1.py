"""Tab 1: Mathematical Signal and DTFT (Student 1)."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QTimer, pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QPushButton, QVBoxLayout, QWidget

from student_1.dtft import dtft, generate_signal
from gui.ui.widgets import AnimatedUpdater, InfoPanel, LabeledSlider, MplCanvas, build_tab_shell


class TabStudent1(QWidget):
    """DTFT exploration tab with persistent Matplotlib artists and 40 ms throttle."""

    signalChanged = pyqtSignal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fs = 100.0
        self._seed = 0
        self._w = np.linspace(-np.pi, np.pi, 400)
        self._request_id = 0
        self._last_N: int | None = None
        self._last_show_phase: bool | None = None

        # Persistent plot artists
        self._ax1 = None
        self._ax2 = None
        self._ax3 = None
        self._stem_marker = None
        self._stem_lines = None
        self._stem_base = None
        self._line_mag = None
        self._line_phase = None
        self._vlines_f1: list = []
        self._vlines_f2: list = []

        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(40)
        self._throttle.timeout.connect(self.update_plot)

        self._build_ui()
        self._animator = AnimatedUpdater(self.canvas, duration_ms=180, parent=self)
        self.update_plot()

    def _build_ui(self) -> None:
        controls = QVBoxLayout()

        self.slider_f1 = LabeledSlider("f1 (Hz)", 1, 40, 5, step=1, decimals=0, suffix=" Hz")
        self.slider_f2 = LabeledSlider("f2 (Hz)", 1, 45, 20, step=1, decimals=0, suffix=" Hz")
        self.slider_a2 = LabeledSlider("Amplitude of f2", 0.0, 2.0, 0.5, step=0.05, decimals=2)
        self.slider_noise = LabeledSlider("Noise std", 0.0, 1.0, 0.2, step=0.05, decimals=2)
        self.slider_N = LabeledSlider("Samples N", 20, 200, 50, step=1, decimals=0)

        self.btn_regen = QPushButton("Regenerate Noise")
        self.chk_phase = QCheckBox("Show phase")
        self.chk_phase.setChecked(True)

        for w in (
            self.slider_f1,
            self.slider_f2,
            self.slider_a2,
            self.slider_noise,
            self.slider_N,
        ):
            w.valueChanged.connect(self._schedule_update)
            w.sliderReleased.connect(self._flush_update)
            controls.addWidget(w)

        controls.addWidget(self.btn_regen)
        controls.addWidget(self.chk_phase)
        controls.addStretch(1)

        self.btn_regen.clicked.connect(self._on_regen)
        self.chk_phase.stateChanged.connect(self._rebuild_and_update)

        self.canvas = MplCanvas()
        self.info = InfoPanel()
        root, _ = build_tab_shell(controls, self.canvas, self.info)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _schedule_update(self) -> None:
        self._throttle.start()

    def _flush_update(self) -> None:
        self._throttle.stop()
        self.update_plot()

    def _on_regen(self) -> None:
        self._seed += 1
        self._flush_update()

    def _rebuild_and_update(self) -> None:
        self._last_show_phase = None
        self.update_plot()

    def set_animations_enabled(self, enabled: bool) -> None:
        self._animator.set_enabled(enabled)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.canvas.set_theme(palette)
        self._last_show_phase = None
        self._animator.reset_state()
        self.update_plot()

    def _build_axes(self, n: np.ndarray, x: np.ndarray, X: np.ndarray,
                    w1: float, w2: float, show_phase: bool) -> None:
        def _init_fig(fig) -> None:
            p = self.canvas.palette
            nrows = 3 if show_phase else 2

            self._ax1 = fig.add_subplot(nrows, 1, 1)
            self._stem_marker, self._stem_lines, self._stem_base = self._ax1.stem(n, x)
            self._stem_marker.set_color(p["accent"])
            self._stem_lines.set_color(p["accent"])
            self._stem_base.set_color(p["grid"])
            self._ax1.set_xlabel("Sample n")
            self._ax1.set_ylabel("Amplitude")
            self.canvas.style_axis(self._ax1)

            self._ax2 = fig.add_subplot(nrows, 1, 2)
            (self._line_mag,) = self._ax2.plot(
                self._w, np.abs(X), color=p["accent"], linewidth=1.6
            )
            self._vlines_f1 = [
                self._ax2.axvline(-w1, color=p["accent3"], linestyle="--", alpha=0.8),
                self._ax2.axvline(w1, color=p["accent3"], linestyle="--", alpha=0.8, label="±ω1"),
            ]
            self._vlines_f2 = [
                self._ax2.axvline(-w2, color=p["accent2"], linestyle="--", alpha=0.8),
                self._ax2.axvline(w2, color=p["accent2"], linestyle="--", alpha=0.8, label="±ω2"),
            ]
            self._ax2.set_title("DTFT Magnitude |X(ω)|")
            self._ax2.set_ylabel("|X(ω)|")
            self._ax2.set_xlim(-np.pi, np.pi)
            self._ax2.legend(loc="upper right", fontsize=8)
            self.canvas.style_axis(self._ax2)

            if show_phase:
                self._ax3 = fig.add_subplot(nrows, 1, 3)
                (self._line_phase,) = self._ax3.plot(
                    self._w, np.angle(X), color=p["warn"], linewidth=1.3
                )
                self._ax3.set_title("DTFT Phase ∠X(ω)")
                self._ax3.set_xlabel("ω (rad/sample)")
                self._ax3.set_ylabel("Phase (rad)")
                self._ax3.set_xlim(-np.pi, np.pi)
                self._ax3.set_ylim(-np.pi - 0.2, np.pi + 0.2)
                self.canvas.style_axis(self._ax3)
            else:
                self._ax3 = None
                self._line_phase = None
                self._ax2.set_xlabel("ω (rad/sample)")

        self.canvas.clear_and_plot(_init_fig)
        self._last_N = len(n)
        self._last_show_phase = show_phase

    def update_plot(self) -> None:
        self._request_id += 1
        f1 = self.slider_f1.value()
        f2 = self.slider_f2.value()
        a2 = self.slider_a2.value()
        noise_std = self.slider_noise.value()
        N = int(self.slider_N.value())
        show_phase = self.chk_phase.isChecked()

        n, x = generate_signal(
            fs=self._fs, N=N, f1=f1, f2=f2, a2=a2, noise_std=noise_std, seed=self._seed
        )
        X = dtft(x, n, self._w)
        self.signalChanged.emit(x)

        w1 = 2.0 * np.pi * f1 / self._fs
        w2 = 2.0 * np.pi * f2 / self._fs

        if self._last_show_phase != show_phase or self._ax1 is None:
            self._build_axes(n, x, X, w1, w2, show_phase)
            self._animator.reset_state()
            immediate = True
        else:
            immediate = False

        if self._last_N != N:
            self._stem_base.set_xdata([0, max(1, N - 1)])
            self._ax1.set_xlim(-1, N)
            self._last_N = N

        xmin, xmax = float(np.min(x)), float(np.max(x))
        pad = max(0.2, 0.1 * (xmax - xmin))
        self._ax1.set_title(
            f"Signal x[n]  (N = {N}, fs = {self._fs:.0f} Hz, seed = {self._seed})"
        )

        mag = np.abs(X)
        target = {
            "stems": {(self._stem_marker, self._stem_lines): (n, x)},
            "lines": {self._line_mag: mag},
            "ylims": {
                self._ax1: (xmin - pad, xmax + pad),
                self._ax2: (0.0, max(1.0, float(np.max(mag)) * 1.1)),
            },
            "vlines": {
                self._vlines_f1[0]: -w1,
                self._vlines_f1[1]: w1,
                self._vlines_f2[0]: -w2,
                self._vlines_f2[1]: w2,
            },
        }
        if show_phase and self._line_phase is not None:
            target["lines"][self._line_phase] = np.angle(X)

        self._animator.animate(target, immediate=immediate)

        self.info.setHtml(
            f"<b>Formula:</b> <code>X(ω) = Σ x[n] · e<sup>-jωn</sup></code><br>"
            f"<b>Expected Peaks:</b> ω = ±2πf / f<sub>s</sub> → "
            f"f<sub>1</sub>={f1:.0f} Hz at <b>±{w1:.3f} rad/sample</b>, "
            f"f<sub>2</sub>={f2:.0f} Hz at <b>±{w2:.3f} rad/sample</b> "
            f"(f<sub>s</sub>={self._fs:.0f} Hz, Nyquist={self._fs/2:.0f} Hz).<br>"
            f"<b>Periodicity:</b> Because <code>e<sup>-j(ω+2π)n</sup> = e<sup>-jωn</sup></code> "
            f"for integer n, the DTFT is strictly periodic with period 2π."
        )
