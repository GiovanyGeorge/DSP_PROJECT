"""Reusable PyQt5 widgets, thread-pool worker, waveform decimator, and error logging."""

from __future__ import annotations

import os
import tempfile
import traceback
import uuid
from typing import Any, Callable

import numpy as np
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from PyQt5.QtCore import (
    QEasingCurve,
    QObject,
    QRunnable,
    Qt,
    QThreadPool,
    QTimer,
    QUrl,
    QVariantAnimation,
    pyqtSignal,
)
from PyQt5.QtMultimedia import QSoundEffect
from PyQt5.QtWidgets import (
    QApplication,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from student_4.audio_filtering import save_wav
from gui.ui.styles import DARK_MPL


def report_error(context: str, exc: Exception, widget: QWidget | None = None) -> None:
    """Log exception to console and display a concise notice in the MainWindow status bar."""
    print(f"[ERROR] {context}: {exc}", file=os.sys.stderr)
    traceback.print_exc()
    win = widget.window() if widget is not None else QApplication.activeWindow()
    if isinstance(win, QMainWindow):
        win.statusBar().showMessage(f"Error ({context}): {exc}", 6000)


def decimate_minmax(
    y: np.ndarray, max_points: int = 2000
) -> tuple[np.ndarray, np.ndarray]:
    """Decimate a 1D signal to at most max_points using min/max per bin for fast plotting."""
    n = len(y)
    if n <= max_points:
        return np.arange(n, dtype=float), y
    num_bins = max(1, max_points // 2)
    step = n // num_bins
    trimmed = y[: num_bins * step].reshape(num_bins, step)
    mins = trimmed.min(axis=1)
    maxs = trimmed.max(axis=1)
    out_y = np.empty(num_bins * 2, dtype=float)
    out_y[0::2] = mins
    out_y[1::2] = maxs
    centers = (np.arange(num_bins, dtype=float) + 0.5) * step
    out_x = np.repeat(centers, 2)
    return out_x, out_y


class WorkerSignals(QObject):
    """Signals emitted by WorkerRunnable."""

    finished = pyqtSignal(int, object)
    error = pyqtSignal(int, str)


class WorkerRunnable(QRunnable):
    """Offload heavy DSP or file I/O computation to QThreadPool."""

    def __init__(
        self, request_id: int, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.fn = fn
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()

    def run(self) -> None:
        try:
            result = self.fn(*self.args, **self.kwargs)
            self.signals.finished.emit(self.request_id, result)
        except Exception as exc:
            print(f"[Worker ERROR] req={self.request_id}: {exc}", file=os.sys.stderr)
            traceback.print_exc()
            self.signals.error.emit(self.request_id, str(exc))


class LabeledSlider(QWidget):
    """A label + QSlider + live value readout supporting integer or scaled float ranges."""

    valueChanged = pyqtSignal(float)
    sliderPressed = pyqtSignal()
    sliderReleased = pyqtSignal()

    def __init__(
        self,
        title: str,
        minimum: float,
        maximum: float,
        value: float,
        step: float = 1.0,
        decimals: int = 0,
        suffix: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._minimum = float(minimum)
        self._step = float(step)
        self._decimals = int(decimals)
        self._suffix = suffix

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        header = QHBoxLayout()
        self._title_label = QLabel(title)
        self._value_label = QLabel()
        self._value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        header.addWidget(self._title_label)
        header.addWidget(self._value_label)
        layout.addLayout(header)

        self._slider = QSlider(Qt.Horizontal)
        self._slider.setTracking(True)
        max_ticks = int(round((maximum - self._minimum) / self._step))
        self._slider.setRange(0, max(0, max_ticks))
        self._slider.setValue(self._to_tick(value))
        self._slider.valueChanged.connect(self._on_slider_changed)
        self._slider.sliderPressed.connect(self.sliderPressed.emit)
        self._slider.sliderReleased.connect(self.sliderReleased.emit)
        layout.addWidget(self._slider)

        self._update_readout(self.value())

    def _to_tick(self, val: float) -> int:
        return int(round((val - self._minimum) / self._step))

    def _from_tick(self, tick: int) -> float:
        return round(self._minimum + tick * self._step, max(self._decimals, 6))

    def _on_slider_changed(self, raw: int) -> None:
        val = self._from_tick(raw)
        self._update_readout(val)
        self.valueChanged.emit(val)

    def _update_readout(self, val: float) -> None:
        fmt = f"{{:.{self._decimals}f}}{{}}"
        self._value_label.setText(fmt.format(val, self._suffix))

    def is_dragging(self) -> bool:
        return self._slider.isSliderDown()

    def value(self) -> float:
        return self._from_tick(self._slider.value())

    def setValue(self, val: float) -> None:
        self._slider.blockSignals(True)
        try:
            self._slider.setValue(self._to_tick(val))
            self._update_readout(self.value())
        finally:
            self._slider.blockSignals(False)

    def setRange(self, minimum: float, maximum: float) -> None:
        cur = self.value()
        self._minimum = float(minimum)
        self._slider.blockSignals(True)
        try:
            max_ticks = int(round((maximum - self._minimum) / self._step))
            self._slider.setRange(0, max(0, max_ticks))
            self._slider.setValue(self._to_tick(cur))
            self._update_readout(self.value())
        finally:
            self._slider.blockSignals(False)

    def setEnabled(self, enabled: bool) -> None:  # noqa: N802
        super().setEnabled(enabled)
        self._slider.setEnabled(enabled)


class MplCanvas(FigureCanvasQTAgg):
    """Matplotlib FigureCanvasQTAgg wrapper with theme support and resize-only tight_layout."""

    def __init__(
        self,
        width: float = 8.0,
        height: float = 5.5,
        dpi: int = 100,
        parent: QWidget | None = None,
    ) -> None:
        self.figure = Figure(figsize=(width, height), dpi=dpi)
        super().__init__(self.figure)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.palette = dict(DARK_MPL)
        self.figure.set_facecolor(self.palette["fig_bg"])

        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(80)
        self._resize_timer.timeout.connect(self.apply_tight_layout)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.palette = dict(palette)
        self.figure.set_facecolor(self.palette["fig_bg"])

    def style_axis(self, ax, show_grid: bool = True) -> None:
        """Apply active theme colors to a Matplotlib Axes."""
        p = self.palette
        ax.set_facecolor(p["ax_bg"])
        ax.tick_params(colors=p["fg"], which="both")
        ax.xaxis.label.set_color(p["fg"])
        ax.yaxis.label.set_color(p["fg"])
        ax.title.set_color(p["fg"])
        for spine in ax.spines.values():
            spine.set_color(p["grid"])
        if show_grid:
            ax.grid(True, color=p["grid"], linestyle="--", alpha=0.45)
        else:
            ax.grid(False)

    def apply_tight_layout(self) -> None:
        """Apply tight_layout safely and redraw."""
        if not self.figure.axes:
            return
        try:
            self.figure.tight_layout(pad=1.5)
            self.draw_idle()
        except Exception as exc:
            report_error("tight_layout", exc, self)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._resize_timer.start()

    def clear_and_plot(self, plot_fn: Callable[[Figure], None]) -> None:
        """Clear figure and rebuild axes (use only for structural/theme changes)."""
        self.figure.clear()
        self.figure.set_facecolor(self.palette["fig_bg"])
        plot_fn(self.figure)
        self.apply_tight_layout()


class InfoPanel(QTextBrowser):
    """Read-only styled QTextBrowser for live DSP formulas and explanations."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setOpenExternalLinks(False)
        self.setMinimumHeight(110)


class AnimatedUpdater(QObject):
    """Smoothly interpolates Matplotlib artists and numeric metrics via QVariantAnimation."""

    finished = pyqtSignal()

    def __init__(
        self,
        canvas: MplCanvas,
        duration_ms: int = 180,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._canvas = canvas
        self._enabled = True
        self._start: dict[str, Any] = {}
        self._current: dict[str, Any] = {}
        self._target: dict[str, Any] = {}

        self._anim = QVariantAnimation(self)
        self._anim.setDuration(duration_ms)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._on_frame)
        self._anim.finished.connect(self._on_finished)

    def is_enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = bool(enabled)
        if not self._enabled and self._anim.state() == QVariantAnimation.Running:
            self._anim.stop()
            self._apply_exact_target()

    def reset_state(self) -> None:
        """Clear cached start/current states (call when axes are rebuilt)."""
        if self._anim.state() == QVariantAnimation.Running:
            self._anim.stop()
        self._start = {}
        self._current = {}
        self._target = {}

    def animate(self, target: dict[str, Any], immediate: bool = False) -> None:
        """Animate from current displayed state to target state, or snap if immediate/disabled."""
        if self._anim.state() == QVariantAnimation.Running:
            self._anim.stop()

        if immediate or not self._enabled or not self._current:
            self._target = target
            self._apply_exact_target()
            return

        self._start = self._snapshot_start(target)
        self._target = target
        self._anim.start()

    def _snapshot_start(self, target: dict[str, Any]) -> dict[str, Any]:
        """Build start state from _current (or target if a key is new or shape changed)."""
        start: dict[str, Any] = {}

        lines = {}
        cur_lines = self._current.get("lines", {})
        for line, new_y in target.get("lines", {}).items():
            old_y = cur_lines.get(line)
            if old_y is not None and len(old_y) == len(new_y):
                lines[line] = np.array(old_y, copy=True)
            else:
                lines[line] = np.array(new_y, copy=True)
        start["lines"] = lines

        stems = {}
        cur_stems = self._current.get("stems", {})
        for key, (x_arr, new_y) in target.get("stems", {}).items():
            old_entry = cur_stems.get(key)
            if old_entry is not None and len(old_entry[1]) == len(new_y):
                stems[key] = (x_arr, np.array(old_entry[1], copy=True))
            else:
                stems[key] = (x_arr, np.array(new_y, copy=True))
        start["stems"] = stems

        ylims = {}
        cur_ylims = self._current.get("ylims", {})
        for ax, new_lim in target.get("ylims", {}).items():
            ylims[ax] = cur_ylims.get(ax, new_lim)
        start["ylims"] = ylims

        vlines = {}
        cur_vlines = self._current.get("vlines", {})
        for vl, new_x in target.get("vlines", {}).items():
            vlines[vl] = cur_vlines.get(vl, new_x)
        start["vlines"] = vlines

        scatters = {}
        cur_scat = self._current.get("scatters", {})
        for sc, new_off in target.get("scatters", {}).items():
            old_off = cur_scat.get(sc)
            if old_off is not None and old_off.shape == new_off.shape:
                scatters[sc] = np.array(old_off, copy=True)
            else:
                scatters[sc] = np.array(new_off, copy=True)
        start["scatters"] = scatters

        images = {}
        cur_imgs = self._current.get("images", {})
        for im, (new_arr, new_clim) in target.get("images", {}).items():
            old_entry = cur_imgs.get(im)
            if old_entry is not None:
                old_arr, old_clim = old_entry
                if old_arr.shape != new_arr.shape:
                    import cv2

                    old_arr = cv2.resize(
                        old_arr,
                        (new_arr.shape[1], new_arr.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                images[im] = (np.array(old_arr, copy=True), old_clim)
            else:
                images[im] = (np.array(new_arr, copy=True), new_clim)
        start["images"] = images

        circles = {}
        cur_circ = self._current.get("circles", {})
        for circ, new_cr in target.get("circles", {}).items():
            circles[circ] = cur_circ.get(circ, new_cr)
        start["circles"] = circles

        bars = {}
        cur_bars = self._current.get("bars", {})
        for rect, (new_h, txt) in target.get("bars", {}).items():
            old_h = cur_bars.get(rect, (new_h, txt))[0]
            bars[rect] = (old_h, txt)
        start["bars"] = bars

        scalars = {}
        cur_scalars = self._current.get("scalars", {})
        for key, (new_val, cb) in target.get("scalars", {}).items():
            old_val = cur_scalars.get(key, (new_val, cb))[0]
            scalars[key] = (old_val, cb)
        start["scalars"] = scalars

        return start

    def _on_frame(self, t_val: float) -> None:
        t = float(t_val)
        cur: dict[str, Any] = {
            "lines": {},
            "stems": {},
            "ylims": {},
            "vlines": {},
            "scatters": {},
            "images": {},
            "circles": {},
            "bars": {},
            "scalars": {},
        }

        for line, new_y in self._target.get("lines", {}).items():
            old_y = self._start["lines"][line]
            y = (1.0 - t) * old_y + t * new_y
            line.set_ydata(y)
            cur["lines"][line] = y

        for key, (x_arr, new_y) in self._target.get("stems", {}).items():
            marker, stemlines = key
            old_y = self._start["stems"][key][1]
            y = (1.0 - t) * old_y + t * new_y
            marker.set_ydata(y)
            stemlines.set_segments([[[xi, 0.0], [xi, yi]] for xi, yi in zip(x_arr, y)])
            cur["stems"][key] = (x_arr, y)

        for ax, (y0_t, y1_t) in self._target.get("ylims", {}).items():
            y0_s, y1_s = self._start["ylims"][ax]
            y0 = (1.0 - t) * y0_s + t * y0_t
            y1 = (1.0 - t) * y1_s + t * y1_t
            ax.set_ylim(y0, y1)
            cur["ylims"][ax] = (y0, y1)

        for vl, new_x in self._target.get("vlines", {}).items():
            old_x = self._start["vlines"][vl]
            x = (1.0 - t) * old_x + t * new_x
            vl.set_xdata([x, x])
            cur["vlines"][vl] = x

        for sc, new_off in self._target.get("scatters", {}).items():
            old_off = self._start["scatters"][sc]
            off = (1.0 - t) * old_off + t * new_off
            sc.set_offsets(off)
            cur["scatters"][sc] = off

        for im, (new_arr, (c0_t, c1_t)) in self._target.get("images", {}).items():
            old_arr, (c0_s, c1_s) = self._start["images"][im]
            blended = (1.0 - t) * old_arr + t * new_arr
            c0 = (1.0 - t) * c0_s + t * c0_t
            c1 = (1.0 - t) * c1_s + t * c1_t
            im.set_data(blended)
            im.set_clim(c0, c1)
            cur["images"][im] = (blended, (c0, c1))

        for circ, ((cx_t, cy_t), r_t) in self._target.get("circles", {}).items():
            (cx_s, cy_s), r_s = self._start["circles"][circ]
            cx = (1.0 - t) * cx_s + t * cx_t
            cy = (1.0 - t) * cy_s + t * cy_t
            r = (1.0 - t) * r_s + t * r_t
            circ.center = (cx, cy)
            circ.set_radius(r)
            cur["circles"][circ] = ((cx, cy), r)

        for rect, (h_t, txt) in self._target.get("bars", {}).items():
            h_s = self._start["bars"][rect][0]
            h = (1.0 - t) * h_s + t * h_t
            rect.set_height(h)
            if txt is not None:
                txt.set_position((rect.get_x() + rect.get_width() / 2.0, h))
                txt.set_text(f"{h:.2f}")
            cur["bars"][rect] = (h, txt)

        for key, (v_t, cb) in self._target.get("scalars", {}).items():
            v_s = self._start["scalars"][key][0]
            v = (1.0 - t) * v_s + t * v_t
            cb(v)
            cur["scalars"][key] = (v, cb)

        self._current = cur
        self._canvas.draw_idle()

    def _on_finished(self) -> None:
        self._apply_exact_target()
        self.finished.emit()

    def _apply_exact_target(self) -> None:
        """Apply exact target values at t=1.0 so final state matches core/ bit-for-bit."""
        for line, new_y in self._target.get("lines", {}).items():
            line.set_ydata(new_y)

        for key, (x_arr, new_y) in self._target.get("stems", {}).items():
            marker, stemlines = key
            marker.set_data(x_arr, new_y)
            stemlines.set_segments([[[xi, 0.0], [xi, yi]] for xi, yi in zip(x_arr, new_y)])

        for ax, (y0, y1) in self._target.get("ylims", {}).items():
            ax.set_ylim(y0, y1)

        for vl, new_x in self._target.get("vlines", {}).items():
            vl.set_xdata([new_x, new_x])

        for sc, new_off in self._target.get("scatters", {}).items():
            sc.set_offsets(new_off)

        for im, (new_arr, (c0, c1)) in self._target.get("images", {}).items():
            im.set_data(new_arr)
            im.set_clim(c0, c1)

        for circ, (center, r) in self._target.get("circles", {}).items():
            circ.center = center
            circ.set_radius(r)

        for rect, (h, txt) in self._target.get("bars", {}).items():
            rect.set_height(h)
            if txt is not None:
                txt.set_position((rect.get_x() + rect.get_width() / 2.0, h))
                txt.set_text(f"{h:.2f}")

        for key, (val, cb) in self._target.get("scalars", {}).items():
            cb(val)

        self._current = self._target
        self._canvas.draw_idle()


class AudioPlayerWidget(QWidget):
    """Play / Stop controls for a numpy audio signal using non-blocking temp WAV I/O."""

    def __init__(self, label: str = "Audio", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._signal: np.ndarray | None = None
        self._fs: int = 8000
        self._temp_path: str | None = None
        self._play_req_id: int = 0
        self._effect = QSoundEffect(self)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)

        self._play_btn = QPushButton(f"Play {label}")
        self._stop_btn = QPushButton("Stop")
        self._play_btn.clicked.connect(self.play)
        self._stop_btn.clicked.connect(self.stop)

        layout.addWidget(self._play_btn, stretch=2)
        layout.addWidget(self._stop_btn, stretch=1)

    def set_audio(self, sig: np.ndarray, fs: int) -> None:
        self._signal = sig
        self._fs = int(fs)

    def play(self) -> None:
        if self._signal is None or len(self._signal) == 0:
            return
        self.stop()
        self._play_req_id += 1
        req_id = self._play_req_id
        sig = self._signal
        fs = self._fs
        old_path = self._temp_path
        tmp = os.path.join(
            tempfile.gettempdir(), f"dsp_gui_{uuid.uuid4().hex[:8]}.wav"
        )

        def _write_wav() -> str:
            if old_path and os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError as exc:
                    print(f"[Audio cleanup] {exc}", file=os.sys.stderr)
            save_wav(tmp, fs, sig)
            return tmp

        worker = WorkerRunnable(req_id, _write_wav)
        worker.signals.finished.connect(self._on_wav_ready)
        worker.signals.error.connect(self._on_wav_error)
        QThreadPool.globalInstance().start(worker)

    def _on_wav_ready(self, req_id: int, path: str) -> None:
        if req_id != self._play_req_id:
            return
        self._temp_path = path
        self._effect.setSource(QUrl.fromLocalFile(path))
        self._effect.setVolume(0.9)
        self._effect.play()

    def _on_wav_error(self, req_id: int, msg: str) -> None:
        if req_id == self._play_req_id:
            report_error("Audio playback", RuntimeError(msg), self)

    def stop(self) -> None:
        self._play_req_id += 1
        if self._effect.isPlaying():
            self._effect.stop()

    def closeEvent(self, event) -> None:  # noqa: N802
        self.stop()
        if self._temp_path and os.path.exists(self._temp_path):
            try:
                os.remove(self._temp_path)
            except OSError as exc:
                print(f"[Audio cleanup] {exc}", file=os.sys.stderr)
            self._temp_path = None
        super().closeEvent(event)


def build_tab_shell(
    controls_layout: QVBoxLayout,
    canvas: MplCanvas,
    info_panel: InfoPanel,
) -> tuple[QWidget, NavigationToolbar2QT]:
    """Build the standard tab layout: left Controls (~25%), right Plot + Explanation."""
    root = QWidget()
    outer = QHBoxLayout(root)
    outer.setContentsMargins(6, 6, 6, 6)

    controls_box = QGroupBox("Controls")
    controls_box.setLayout(controls_layout)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(controls_box)
    scroll.setMinimumWidth(250)

    plot_container = QWidget()
    plot_layout = QVBoxLayout(plot_container)
    plot_layout.setContentsMargins(0, 0, 0, 0)
    toolbar = NavigationToolbar2QT(canvas, plot_container)
    plot_layout.addWidget(toolbar)
    plot_layout.addWidget(canvas, stretch=1)

    exp_box = QGroupBox("Explanation")
    exp_layout = QVBoxLayout(exp_box)
    exp_layout.setContentsMargins(6, 6, 6, 6)
    exp_layout.addWidget(info_panel)

    right_splitter = QSplitter(Qt.Vertical)
    right_splitter.addWidget(plot_container)
    right_splitter.addWidget(exp_box)
    right_splitter.setStretchFactor(0, 4)
    right_splitter.setStretchFactor(1, 1)
    right_splitter.setSizes([580, 170])

    main_splitter = QSplitter(Qt.Horizontal)
    main_splitter.addWidget(scroll)
    main_splitter.addWidget(right_splitter)
    main_splitter.setStretchFactor(0, 1)
    main_splitter.setStretchFactor(1, 3)
    main_splitter.setSizes([300, 950])

    outer.addWidget(main_splitter)
    return root, toolbar
