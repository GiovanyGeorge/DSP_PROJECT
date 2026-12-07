"""Tab 5: 2D Fourier Transform and Circular Image Filtering (Student 5)."""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib.patches import Circle
from PyQt5.QtCore import QThreadPool, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QButtonGroup,
    QLabel,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from student_5.image_filtering import apply_mask, fft_shifted, log_spectrum
from gui.ui.widgets import (
    AnimatedUpdater,
    InfoPanel,
    LabeledSlider,
    MplCanvas,
    WorkerRunnable,
    build_tab_shell,
    report_error,
)


class TabStudent5(QWidget):
    """2D FFT circular LPF/HPF with cached FFT/distance grid, drag downscaling, and worker thread."""

    importImageRequested = pyqtSignal()

    def __init__(self, img: np.ndarray, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._request_id = 0
        self._last_mode: str | None = None

        # Cached full-res & drag-res FFT and distance grids
        self._img: np.ndarray = img
        self._F: np.ndarray = np.array([])
        self._log_spec: np.ndarray = np.array([])
        self._dist: np.ndarray = np.array([])

        self._scale: float = 1.0
        self._F_small: np.ndarray = np.array([])
        self._dist_small: np.ndarray = np.array([])

        # Persistent artists
        self._ax_spec = None
        self._ax_lp = None
        self._ax_hp = None
        self._im_lp = None
        self._im_hp = None
        self._circle = None

        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(40)
        self._throttle.timeout.connect(self._on_throttle)

        self._build_image_cache(img)
        self._build_ui()
        self._animator = AnimatedUpdater(self.canvas, duration_ms=180, parent=self)
        self.update_plot(full_res=True)

    def _build_image_cache(self, img: np.ndarray) -> None:
        self._img = img
        rows, cols = img.shape
        Y, X = np.mgrid[:rows, :cols]
        cy, cx = rows // 2, cols // 2
        self._dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
        self._F = fft_shifted(img)
        self._log_spec = log_spectrum(self._F)

        max_side = max(rows, cols)
        if max_side > 256:
            self._scale = 256.0 / max_side
            sw = max(16, int(round(cols * self._scale)))
            sh = max(16, int(round(rows * self._scale)))
            small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
            Ys, Xs = np.mgrid[:sh, :sw]
            self._dist_small = np.sqrt((Xs - sw // 2) ** 2 + (Ys - sh // 2) ** 2)
            self._F_small = fft_shifted(small)
        else:
            self._scale = 1.0
            self._dist_small = self._dist
            self._F_small = self._F

    def _build_ui(self) -> None:
        controls = QVBoxLayout()

        self.btn_import_image = QPushButton("Import Image...")
        self.btn_import_image.clicked.connect(self.importImageRequested.emit)
        controls.addWidget(self.btn_import_image)

        max_r = max(10, min(self._img.shape) // 2)
        self.slider_radius = LabeledSlider(
            "Cutoff Radius", 1, max_r, min(30, max_r), step=1, decimals=0, suffix=" px"
        )

        controls.addWidget(self.slider_radius)
        controls.addSpacing(8)
        controls.addWidget(QLabel("Filter View:"))

        self.radio_both = QRadioButton("Both (Low-pass + High-pass)")
        self.radio_low = QRadioButton("Low-pass only")
        self.radio_high = QRadioButton("High-pass only")
        self.radio_both.setChecked(True)

        self._btn_group = QButtonGroup(self)
        for rb in (self.radio_both, self.radio_low, self.radio_high):
            self._btn_group.addButton(rb)
            controls.addWidget(rb)
            rb.toggled.connect(self._on_mode_changed)

        self.slider_radius.valueChanged.connect(self._throttle.start)
        self.slider_radius.sliderReleased.connect(self._flush_full_res)
        controls.addStretch(1)

        self.canvas = MplCanvas()
        self.info = InfoPanel()
        root, _ = build_tab_shell(controls, self.canvas, self.info)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _current_mode(self) -> str:
        if self.radio_both.isChecked():
            return "both"
        if self.radio_low.isChecked():
            return "low"
        return "high"

    def _on_throttle(self) -> None:
        self.update_plot(full_res=not self.slider_radius.is_dragging())

    def _flush_full_res(self) -> None:
        self._throttle.stop()
        self.update_plot(full_res=True)

    def _on_mode_changed(self) -> None:
        self._last_mode = None
        self.update_plot(full_res=True)

    def set_image(self, img: np.ndarray) -> None:
        self._build_image_cache(img)
        max_r = max(10, min(img.shape) // 2)
        self.slider_radius.setRange(1, max_r)
        if self.slider_radius.value() > max_r:
            self.slider_radius.setValue(min(30, max_r))
        self._last_mode = None
        self.update_plot(full_res=True)

    def set_animations_enabled(self, enabled: bool) -> None:
        self._animator.set_enabled(enabled)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.canvas.set_theme(palette)
        self._last_mode = None
        self._animator.reset_state()
        self.update_plot(full_res=True)

    def _compute_sync(self, radius: int, mode: str, full_res: bool) -> dict:
        if full_res or self._scale == 1.0:
            F, dist, r_eff = self._F, self._dist, float(radius)
        else:
            F, dist, r_eff = self._F_small, self._dist_small, float(radius) * self._scale

        lp_mask = (dist <= r_eff).astype(float)
        img_lp = apply_mask(F, lp_mask) if mode in ("both", "low") else None
        img_hp = apply_mask(F, 1.0 - lp_mask) if mode in ("both", "high") else None
        return {
            "radius": radius,
            "mode": mode,
            "img_lp": img_lp,
            "img_hp": img_hp,
        }

    def update_plot(self, full_res: bool = True) -> None:
        self._request_id += 1
        req_id = self._request_id
        radius = int(self.slider_radius.value())
        mode = self._current_mode()

        if self._last_mode is None:
            res = self._compute_sync(radius, mode, full_res=True)
            self._apply_result(req_id, res)
            return

        worker = WorkerRunnable(req_id, self._compute_sync, radius, mode, full_res)
        worker.signals.finished.connect(self._apply_result)
        worker.signals.error.connect(lambda rid, msg: self._on_worker_error(rid, msg))
        QThreadPool.globalInstance().start(worker)

    def _on_worker_error(self, req_id: int, msg: str) -> None:
        if req_id == self._request_id:
            report_error("Tab 5 worker", RuntimeError(msg), self)

    def _build_axes(self, res: dict) -> None:
        rows, cols = self._img.shape
        cy, cx = rows // 2, cols // 2
        radius = res["radius"]
        mode = res["mode"]

        def _init_fig(fig) -> None:
            p = self.canvas.palette

            def _imshow(ax, data, title: str):
                im = ax.imshow(data, cmap="gray", extent=(-0.5, cols - 0.5, rows - 0.5, -0.5))
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                self.canvas.style_axis(ax, show_grid=False)
                return im

            self._ax_lp = None
            self._ax_hp = None
            self._im_lp = None
            self._im_hp = None

            if mode == "both":
                ax1 = fig.add_subplot(2, 2, 1)
                _imshow(ax1, self._img, f"Original ({rows}×{cols})")

                self._ax_spec = fig.add_subplot(2, 2, 2)
                _imshow(self._ax_spec, self._log_spec, f"2D Log Spectrum (r = {radius} px)")
                self._circle = Circle(
                    (cx, cy), radius, fill=False, edgecolor=p["accent2"],
                    linestyle="--", linewidth=1.6
                )
                self._ax_spec.add_patch(self._circle)

                self._ax_lp = fig.add_subplot(2, 2, 3)
                self._im_lp = _imshow(self._ax_lp, res["img_lp"], "Low-pass (Blur / Smooth)")

                self._ax_hp = fig.add_subplot(2, 2, 4)
                self._im_hp = _imshow(self._ax_hp, res["img_hp"], "High-pass (Edges / Details)")
            else:
                ax1 = fig.add_subplot(1, 3, 1)
                _imshow(ax1, self._img, "Original")

                self._ax_spec = fig.add_subplot(1, 3, 2)
                _imshow(self._ax_spec, self._log_spec, f"2D Log Spectrum (r = {radius} px)")
                self._circle = Circle(
                    (cx, cy), radius, fill=False, edgecolor=p["accent2"],
                    linestyle="--", linewidth=1.6
                )
                self._ax_spec.add_patch(self._circle)

                ax3 = fig.add_subplot(1, 3, 3)
                if mode == "low":
                    self._ax_lp = ax3
                    self._im_lp = _imshow(ax3, res["img_lp"], "Low-pass Result")
                else:
                    self._ax_hp = ax3
                    self._im_hp = _imshow(ax3, res["img_hp"], "High-pass Result")

        self.canvas.clear_and_plot(_init_fig)
        self._last_mode = mode

    def _apply_result(self, req_id: int, res: dict) -> None:
        if req_id != self._request_id:
            return

        radius = res["radius"]
        mode = res["mode"]
        rows, cols = self._img.shape
        cy, cx = rows // 2, cols // 2

        if self._last_mode != mode or self._ax_spec is None:
            self._build_axes(res)
            self._animator.reset_state()
            immediate = True
        else:
            immediate = False

        self._ax_spec.set_title(f"2D Log Spectrum (r = {radius} px)")
        images: dict = {}
        if res["img_lp"] is not None and self._im_lp is not None:
            lp = res["img_lp"]
            images[self._im_lp] = (lp, (float(lp.min()), max(float(lp.max()), 1.0)))
        if res["img_hp"] is not None and self._im_hp is not None:
            hp = res["img_hp"]
            images[self._im_hp] = (hp, (float(hp.min()), max(float(hp.max()), 1.0)))

        target = {
            "images": images,
            "circles": {self._circle: ((cx, cy), float(radius))},
        }
        self._animator.animate(target, immediate=immediate)

        self.info.setHtml(
            f"<b>2D Fourier Transform:</b> <code>F = fftshift(fft2(img))</code> places the DC / low "
            f"spatial frequencies at the center <code>({cx}, {cy})</code>.<br>"
            f"<b>Low-pass (dist ≤ {radius} px):</b> Keeps smooth intensity variations → <b>blurs</b> the image.<br>"
            f"<b>High-pass (dist &gt; {radius} px):</b> Keeps rapid intensity transitions → extracts <b>edges</b> and fine textures."
        )
