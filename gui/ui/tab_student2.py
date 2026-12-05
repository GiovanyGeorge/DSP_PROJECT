"""Tab 2: Convolution Theorem and Difference Equation (Student 2)."""

from __future__ import annotations

import numpy as np
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QLabel, QVBoxLayout, QWidget

from student_1.dtft import generate_signal
from student_2.convolution import difference_equation, moving_average
from gui.ui.widgets import AnimatedUpdater, InfoPanel, LabeledSlider, MplCanvas, build_tab_shell


class TabStudent2(QWidget):
    """Moving-average convolution and first-order IIR difference equation with persistent lines."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        _, self._x = generate_signal()
        self._request_id = 0
        self._initialized = False

        self._ax1 = None
        self._ax2 = None
        self._ax3 = None
        self._line_x = None
        self._line_yt = None
        self._line_yf = None
        self._line_diff = None

        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(40)
        self._throttle.timeout.connect(self.update_plot)

        self._build_ui()
        self._animator = AnimatedUpdater(self.canvas, duration_ms=180, parent=self)
        self.update_plot()

    def _build_ui(self) -> None:
        controls = QVBoxLayout()

        self.slider_M = LabeledSlider(
            "Moving-average length M", 1, 21, 5, step=1, decimals=0
        )
        self.slider_a = LabeledSlider(
            "Difference coeff a", -1.2, 1.2, 0.9, step=0.01, decimals=2
        )

        self.lbl_match = QLabel()
        self.lbl_match.setWordWrap(True)
        self.lbl_stability = QLabel()
        self.lbl_stability.setWordWrap(True)

        for w in (self.slider_M, self.slider_a):
            w.valueChanged.connect(self._throttle.start)
            w.sliderReleased.connect(self._flush_update)

        controls.addWidget(self.slider_M)
        controls.addWidget(self.slider_a)
        controls.addSpacing(8)
        controls.addWidget(self.lbl_match)
        controls.addWidget(self.lbl_stability)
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

    def set_signal(self, x: np.ndarray) -> None:
        self._x = np.asarray(x, dtype=float)
        self.update_plot()

    def set_animations_enabled(self, enabled: bool) -> None:
        self._animator.set_enabled(enabled)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.canvas.set_theme(palette)
        self._initialized = False
        self._animator.reset_state()
        self.update_plot()

    def _build_axes(self, y_time: np.ndarray, y_freq: np.ndarray, y_diff: np.ndarray, M: int, a: float) -> None:
        def _init_fig(fig) -> None:
            p = self.canvas.palette

            self._ax1 = fig.add_subplot(3, 1, 1)
            (self._line_x,) = self._ax1.plot(self._x, color=p["accent"], linewidth=1.4)
            self._ax1.set_title("Input Signal x[n]")
            self._ax1.set_ylabel("Amplitude")
            self.canvas.style_axis(self._ax1)

            self._ax2 = fig.add_subplot(3, 1, 2)
            (self._line_yt,) = self._ax2.plot(
                y_time, color=p["accent"], linewidth=1.8, label="Time domain (conv)"
            )
            (self._line_yf,) = self._ax2.plot(
                y_freq, "--", color=p["accent2"], linewidth=1.6, label="Freq domain (FFT)"
            )
            self._ax2.set_title(f"{M}-Point Moving Average Output")
            self._ax2.set_ylabel("Amplitude")
            self._ax2.legend(loc="upper right", fontsize=8)
            self.canvas.style_axis(self._ax2)

            self._ax3 = fig.add_subplot(3, 1, 3)
            (self._line_diff,) = self._ax3.plot(y_diff, color=p["accent3"], linewidth=1.5)
            self._ax3.set_title(f"Difference Equation: y[n] = {a:.2f}·y[n-1] + x[n]")
            self._ax3.set_xlabel("Sample n")
            self._ax3.set_ylabel("Amplitude")
            self.canvas.style_axis(self._ax3)

        self.canvas.clear_and_plot(_init_fig)
        self._initialized = True

    def update_plot(self) -> None:
        self._request_id += 1
        M = int(self.slider_M.value())
        a = round(float(self.slider_a.value()), 2)

        _, y_time, y_freq, match = moving_average(self._x, M)
        y_diff, is_stable = difference_equation(self._x, a)

        if match:
            self.lbl_match.setText("Time == Frequency domain: True")
            self.lbl_match.setStyleSheet("color: #22c55e; font-weight: bold;")
        else:
            self.lbl_match.setText("Time == Frequency domain: False")
            self.lbl_match.setStyleSheet("color: #ef4444; font-weight: bold;")

        if is_stable:
            self.lbl_stability.setText(f"System Status: STABLE (|a| = {abs(a):.2f} < 1)")
            self.lbl_stability.setStyleSheet("color: #22c55e; font-weight: bold;")
        else:
            self.lbl_stability.setText(
                f"WARNING: UNSTABLE (|a| = {abs(a):.2f} >= 1) — output diverges!"
            )
            self.lbl_stability.setStyleSheet("color: #ef4444; font-weight: bold;")

        if not self._initialized or self._ax1 is None:
            self._build_axes(y_time, y_freq, y_diff, M, a)
            self._animator.reset_state()
            immediate = True
        else:
            immediate = False

        p = self.canvas.palette
        nx = np.arange(len(self._x))
        ny = np.arange(len(y_time))
        self._line_x.set_xdata(nx)
        self._ax1.set_xlim(0, max(1, len(self._x) - 1))
        xmin, xmax = float(np.min(self._x)), float(np.max(self._x))
        pad1 = max(0.2, 0.1 * (xmax - xmin))

        self._line_yt.set_xdata(ny)
        self._line_yf.set_xdata(ny)
        self._ax2.set_xlim(0, max(1, len(y_time) - 1))
        ymin2, ymax2 = float(np.min(y_time)), float(np.max(y_time))
        pad2 = max(0.2, 0.1 * (ymax2 - ymin2))
        self._ax2.set_title(f"{M}-Point Moving Average Output")

        self._line_diff.set_xdata(nx)
        self._line_diff.set_color(p["accent3"] if is_stable else p["accent2"])
        self._ax3.set_xlim(0, max(1, len(y_diff) - 1))
        ymin3, ymax3 = float(np.min(y_diff)), float(np.max(y_diff))
        pad3 = max(0.2, 0.1 * (ymax3 - ymin3))
        self._ax3.set_title(f"Difference Equation: y[n] = {a:.2f}·y[n-1] + x[n]")

        target = {
            "lines": {
                self._line_x: self._x,
                self._line_yt: y_time,
                self._line_yf: y_freq,
                self._line_diff: y_diff,
            },
            "ylims": {
                self._ax1: (xmin - pad1, xmax + pad1),
                self._ax2: (ymin2 - pad2, ymax2 + pad2),
                self._ax3: (ymin3 - pad3, ymax3 + pad3),
            },
        }
        self._animator.animate(target, immediate=immediate)

        self.info.setHtml(
            f"<b>Convolution Theorem:</b> <code>y[n] = (x * h)[n]  ⟺  Y(k) = X(k)·H(k)</code><br>"
            f"Zero-padding both x[n] (len {len(self._x)}) and h[n] (len {M}) to "
            f"<code>N = {len(self._x) + M - 1}</code> avoids circular wrap-around so FFT multiplication "
            f"matches linear convolution.<br>"
            f"<b>BIBO Stability:</b> The first-order IIR system has a single pole at <code>z = {a:.2f}</code>; "
            f"it is stable if and only if <code>|a| &lt; 1</code>."
        )
