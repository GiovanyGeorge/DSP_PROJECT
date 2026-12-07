"""Tab 6: Periodic Noise Removal and PSNR Evaluation (Student 6)."""

from __future__ import annotations

import cv2
import numpy as np
from matplotlib.patches import Circle
from PyQt5.QtCore import Qt, QThreadPool, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QCheckBox,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from student_5.image_filtering import fft_shifted, log_spectrum
from student_6.image_denoising import (
    add_periodic_noise,
    auto_detect_noise_peaks,
    mse,
    notch_mask,
    psnr,
    restore,
)
from gui.ui.widgets import (
    AnimatedUpdater,
    InfoPanel,
    LabeledSlider,
    MplCanvas,
    WorkerRunnable,
    build_tab_shell,
    report_error,
)


class TabStudent6(QWidget):
    """2D notch-reject filtering with drag downscaling, persistent artists, and worker thread."""

    importImageRequested = pyqtSignal()

    def __init__(self, img: np.ndarray, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._request_id = 0
        self._initialized = False

        # Cached full-res & drag-res images
        self._img: np.ndarray = img
        self._img_small: np.ndarray = img
        self._scale: float = 1.0
        self._build_image_cache(img)

        # Persistent artists
        self._im_noisy = None
        self._im_rest = None
        self._im_spec = None
        self._im_mask = None
        self._ax_noisy = None
        self._ax_rest = None
        self._ax_mask = None
        self._ax_bars = None
        self._circles: list[Circle] = []
        self._bars = None
        self._bar_texts: list = []
        self._table_items: list[list[QTableWidgetItem]] = []

        self._throttle = QTimer(self)
        self._throttle.setSingleShot(True)
        self._throttle.setInterval(40)
        self._throttle.timeout.connect(self._on_throttle)

        self._build_ui()
        self._animator = AnimatedUpdater(self.canvas, duration_ms=180, parent=self)
        self.update_plot(full_res=True)

    def _build_image_cache(self, img: np.ndarray) -> None:
        self._img = img
        rows, cols = img.shape
        max_side = max(rows, cols)
        if max_side > 256:
            self._scale = 256.0 / max_side
            sw = max(16, int(round(cols * self._scale)))
            sh = max(16, int(round(rows * self._scale)))
            self._img_small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            self._scale = 1.0
            self._img_small = img

    def _build_ui(self) -> None:
        controls = QVBoxLayout()

        self.btn_import_image = QPushButton("Import Image...")
        self.btn_import_image.clicked.connect(self.importImageRequested.emit)
        controls.addWidget(self.btn_import_image)

        self.slider_u0 = LabeledSlider("Noise u0", -60, 60, 20, step=1, decimals=0)
        self.slider_v0 = LabeledSlider("Noise v0", -60, 60, 20, step=1, decimals=0)
        self.slider_amp = LabeledSlider("Noise Amplitude", 0, 100, 40, step=1, decimals=0)
        self.slider_radius = LabeledSlider("Notch Radius", 1, 15, 5, step=1, decimals=0, suffix=" px")

        self.chk_auto = QCheckBox("Auto-detect noise frequency")
        self.chk_auto.setChecked(False)

        self.slider_notch_u = LabeledSlider("Notch u", -60, 60, 20, step=1, decimals=0)
        self.slider_notch_v = LabeledSlider("Notch v", -60, 60, 20, step=1, decimals=0)

        self.lbl_detect_match = QLabel("Manual notch mode")
        self.lbl_detect_match.setWordWrap(True)

        self.table = QTableWidget(2, 3)
        self.table.setHorizontalHeaderLabels(["Image", "MSE", "PSNR (dB)"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMaximumHeight(95)

        self._table_items = []
        for r_idx, label in enumerate(("Noisy", "Restored")):
            row_items = []
            for c_idx, txt in enumerate((label, "0.00", "0.00")):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(r_idx, c_idx, item)
                row_items.append(item)
            self._table_items.append(row_items)

        self.lbl_improvement = QLabel()
        self.lbl_improvement.setWordWrap(True)

        self._all_sliders = (
            self.slider_u0,
            self.slider_v0,
            self.slider_amp,
            self.slider_radius,
            self.slider_notch_u,
            self.slider_notch_v,
        )
        for w in self._all_sliders:
            w.valueChanged.connect(self._throttle.start)
            w.sliderReleased.connect(self._flush_full_res)
            controls.addWidget(w)

        controls.insertWidget(5, self.chk_auto)
        controls.addWidget(self.lbl_detect_match)
        controls.addSpacing(4)
        controls.addWidget(self.table)
        controls.addWidget(self.lbl_improvement)
        controls.addStretch(1)

        self.chk_auto.stateChanged.connect(self._on_auto_toggled)

        self.canvas = MplCanvas()
        self.info = InfoPanel()
        root, _ = build_tab_shell(controls, self.canvas, self.info)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(root)

    def _any_dragging(self) -> bool:
        return any(s.is_dragging() for s in self._all_sliders)

    def _on_throttle(self) -> None:
        self.update_plot(full_res=not self._any_dragging())

    def _flush_full_res(self) -> None:
        self._throttle.stop()
        self.update_plot(full_res=True)

    def _on_auto_toggled(self) -> None:
        auto = self.chk_auto.isChecked()
        self.slider_notch_u.setEnabled(not auto)
        self.slider_notch_v.setEnabled(not auto)
        self.update_plot(full_res=True)

    def set_image(self, img: np.ndarray) -> None:
        self._build_image_cache(img)
        self._initialized = False
        self.update_plot(full_res=True)

    def set_animations_enabled(self, enabled: bool) -> None:
        self._animator.set_enabled(enabled)

    def set_theme(self, palette: dict[str, str]) -> None:
        self.canvas.set_theme(palette)
        self._initialized = False
        self._animator.reset_state()
        self.update_plot(full_res=True)

    def _compute_sync(
        self,
        u0: int,
        v0: int,
        amp: float,
        radius: int,
        auto: bool,
        nu: int,
        nv: int,
        full_res: bool,
    ) -> dict:
        img = self._img if (full_res or self._scale == 1.0) else self._img_small
        r_eff = radius if (full_res or self._scale == 1.0) else max(1.0, radius * self._scale)

        noisy = add_periodic_noise(img, u0, v0, amp)
        Fn = fft_shifted(noisy)
        log_fn = log_spectrum(Fn)

        if auto:
            peaks = auto_detect_noise_peaks(Fn, exclude_dc_radius=10, k=1)
            if not peaks:
                peaks = [(0, 0), (0, 0)]
        else:
            peaks = [(nu, nv), (-nu, -nv)]

        mask = notch_mask(img.shape, peaks, r_eff)
        restored = restore(noisy, mask)

        return {
            "u0": u0,
            "v0": v0,
            "radius": radius,
            "auto": auto,
            "peaks": peaks,
            "noisy": noisy,
            "restored": restored,
            "log_fn": log_fn,
            "mask": mask,
            "mse_noisy": mse(img, noisy),
            "psnr_noisy": psnr(img, noisy),
            "mse_rest": mse(img, restored),
            "psnr_rest": psnr(img, restored),
        }

    def update_plot(self, full_res: bool = True) -> None:
        self._request_id += 1
        req_id = self._request_id
        u0 = int(self.slider_u0.value())
        v0 = int(self.slider_v0.value())
        amp = float(self.slider_amp.value())
        radius = int(self.slider_radius.value())
        auto = self.chk_auto.isChecked()
        nu = int(self.slider_notch_u.value())
        nv = int(self.slider_notch_v.value())

        if not self._initialized:
            res = self._compute_sync(u0, v0, amp, radius, auto, nu, nv, full_res=True)
            self._apply_result(req_id, res)
            return

        worker = WorkerRunnable(
            req_id, self._compute_sync, u0, v0, amp, radius, auto, nu, nv, full_res
        )
        worker.signals.finished.connect(self._apply_result)
        worker.signals.error.connect(lambda rid, msg: self._on_worker_error(rid, msg))
        QThreadPool.globalInstance().start(worker)

    def _on_worker_error(self, req_id: int, msg: str) -> None:
        if req_id == self._request_id:
            report_error("Tab 6 worker", RuntimeError(msg), self)

    def _build_axes(self, res: dict) -> None:
        rows, cols = self._img.shape
        cy, cx = rows // 2, cols // 2

        def _init_fig(fig) -> None:
            p = self.canvas.palette

            def _imshow(ax, data, title: str):
                im = ax.imshow(data, cmap="gray", extent=(-0.5, cols - 0.5, rows - 0.5, -0.5))
                ax.set_title(title)
                ax.set_xticks([])
                ax.set_yticks([])
                self.canvas.style_axis(ax, show_grid=False)
                return im

            ax1 = fig.add_subplot(2, 3, 1)
            _imshow(ax1, self._img, "Original")

            self._ax_noisy = fig.add_subplot(2, 3, 2)
            self._im_noisy = _imshow(
                self._ax_noisy, res["noisy"], f"Noisy (PSNR {res['psnr_noisy']:.2f} dB)"
            )

            self._ax_rest = fig.add_subplot(2, 3, 3)
            self._im_rest = _imshow(
                self._ax_rest, res["restored"], f"Restored (PSNR {res['psnr_rest']:.2f} dB)"
            )

            ax4 = fig.add_subplot(2, 3, 4)
            self._im_spec = _imshow(ax4, res["log_fn"], "Noisy 2D Spectrum")
            self._circles = []
            for pu, pv in res["peaks"][:2]:
                circ = Circle(
                    (cx + pu, cy + pv), max(res["radius"], 4), fill=False,
                    edgecolor=p["accent2"], linestyle="--", linewidth=1.4
                )
                ax4.add_patch(circ)
                self._circles.append(circ)

            self._ax_mask = fig.add_subplot(2, 3, 5)
            self._im_mask = _imshow(
                self._ax_mask, res["mask"], f"Notch Mask (r = {res['radius']} px)"
            )

            self._ax_bars = fig.add_subplot(2, 3, 6)
            pn = res["psnr_noisy"] if np.isfinite(res["psnr_noisy"]) else 0.0
            pr = res["psnr_rest"] if np.isfinite(res["psnr_rest"]) else 0.0
            self._bars = self._ax_bars.bar(
                ["Noisy", "Restored"], [pn, pr], color=[p["accent2"], p["accent3"]]
            )
            self._ax_bars.set_title("PSNR Comparison (dB)")
            self._ax_bars.set_ylabel("PSNR (dB)")
            self._ax_bars.set_ylim(0, max(50.0, pn * 1.2, pr * 1.2))
            self._bar_texts = []
            for bar in self._bars:
                h = bar.get_height()
                txt = self._ax_bars.text(
                    bar.get_x() + bar.get_width() / 2.0, h,
                    f"{h:.2f}", ha="center", va="bottom", color=p["fg"], fontsize=8
                )
                self._bar_texts.append(txt)
            self.canvas.style_axis(self._ax_bars)

        self.canvas.clear_and_plot(_init_fig)
        self._initialized = True

    def _apply_result(self, req_id: int, res: dict) -> None:
        if req_id != self._request_id:
            return

        u0, v0 = res["u0"], res["v0"]
        radius = res["radius"]
        peaks = res["peaks"]
        mse_noisy, psnr_noisy = res["mse_noisy"], res["psnr_noisy"]
        mse_rest, psnr_rest = res["mse_rest"], res["psnr_rest"]
        gain = psnr_rest - psnr_noisy

        if res["auto"]:
            det_u, det_v = peaks[0]
            self.slider_notch_u.setValue(det_u)
            self.slider_notch_v.setValue(det_v)
            correct = (det_u == u0 and det_v == v0) or (det_u == -u0 and det_v == -v0)
            if correct:
                self.lbl_detect_match.setText(
                    f"Detected ({det_u}, {det_v}) — Detected correctly: Yes"
                )
                self.lbl_detect_match.setStyleSheet("color: #22c55e; font-weight: bold;")
            else:
                self.lbl_detect_match.setText(
                    f"Detected ({det_u}, {det_v}) vs true ({u0}, {v0}) — Detected correctly: No"
                )
                self.lbl_detect_match.setStyleSheet("color: #ef4444; font-weight: bold;")
        else:
            self.lbl_detect_match.setText("Manual notch mode")
            self.lbl_detect_match.setStyleSheet("")

        self.lbl_improvement.setStyleSheet(
            "color: #22c55e; font-weight: bold;" if gain > 0 else "color: #ef4444; font-weight: bold;"
        )

        if not self._initialized or self._im_noisy is None:
            self._build_axes(res)
            self._animator.reset_state()
            immediate = True
        else:
            immediate = False

        rows, cols = self._img.shape
        cy, cx = rows // 2, cols // 2

        self._ax_noisy.set_title(f"Noisy (PSNR {psnr_noisy:.2f} dB)")
        self._ax_rest.set_title(f"Restored (PSNR {psnr_rest:.2f} dB)")
        self._ax_mask.set_title(f"Notch Mask (r = {radius} px)")

        pn = psnr_noisy if np.isfinite(psnr_noisy) else 0.0
        pr = psnr_rest if np.isfinite(psnr_rest) else 0.0

        circles_target = {
            circ: ((cx + pu, cy + pv), float(max(radius, 4)))
            for circ, (pu, pv) in zip(self._circles, peaks[:2])
        }

        target = {
            "images": {
                self._im_noisy: (
                    res["noisy"],
                    (float(res["noisy"].min()), max(float(res["noisy"].max()), 1.0)),
                ),
                self._im_rest: (
                    res["restored"],
                    (float(res["restored"].min()), max(float(res["restored"].max()), 1.0)),
                ),
                self._im_spec: (
                    res["log_fn"],
                    (float(res["log_fn"].min()), max(float(res["log_fn"].max()), 1.0)),
                ),
                self._im_mask: (res["mask"], (0.0, 1.0)),
            },
            "circles": circles_target,
            "bars": {
                self._bars[0]: (pn, self._bar_texts[0]),
                self._bars[1]: (pr, self._bar_texts[1]),
            },
            "ylims": {
                self._ax_bars: (0.0, max(50.0, pn * 1.2, pr * 1.2)),
            },
            "scalars": {
                "mse_noisy": (mse_noisy, lambda v: self._table_items[0][1].setText(f"{v:.2f}")),
                "psnr_noisy": (psnr_noisy, lambda v: self._table_items[0][2].setText(f"{v:.2f}")),
                "mse_rest": (mse_rest, lambda v: self._table_items[1][1].setText(f"{v:.2f}")),
                "psnr_rest": (psnr_rest, lambda v: self._table_items[1][2].setText(f"{v:.2f}")),
                "gain": (gain, lambda v: self.lbl_improvement.setText(f"PSNR Improvement: {v:+.2f} dB")),
            },
        }
        self._animator.animate(target, immediate=immediate)

        self.info.setHtml(
            f"<b>Periodic Noise in 2D FFT:</b> A spatial sinusoid <code>A·sin(2π(u<sub>0</sub>x/W + v<sub>0</sub>y/H))</code> "
            f"appears as two symmetric conjugate bright dots at <code>(cx ± {u0}, cy ± {v0})</code>.<br>"
            f"<b>Notch Rejection:</b> Zeroing two small circles of radius {radius} px around those dots removes the "
            f"stripes without blurring edges, improving PSNR by <b>{gain:+.2f} dB</b>."
        )
