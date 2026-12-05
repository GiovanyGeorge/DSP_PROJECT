"""Stress tests for rapid slider updates, request-ID race safety, and float slider rounding."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"

import numpy as np
from PyQt5.QtCore import QEventLoop, QThreadPool, QTimer, QVariantAnimation
from PyQt5.QtWidgets import QApplication

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR
from gui.ui.main_window import MainWindow
from gui.ui.widgets import LabeledSlider
from student_1 import dtft as s1_dtft
from student_2 import convolution as s2_conv
from student_3 import audio_analysis as s3_audio
from student_4 import audio_filtering as s4_filter
from student_5 import image_filtering as s5_img
from student_6 import image_denoising as s6_denoise


_APP: QApplication | None = None


def _get_app() -> QApplication:
    global _APP
    if _APP is None:
        inst = QApplication.instance()
        _APP = inst if inst is not None else QApplication([])
    return _APP


def _flush(app: QApplication, wait_anim: bool = True) -> None:
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()
    if wait_anim:
        loop = QEventLoop()
        QTimer.singleShot(260, loop.quit)
        loop.exec_()
        app.processEvents()


def test_labeled_slider_float_scaling_bijective() -> None:
    _get_app()
    s = LabeledSlider("r", 0.80, 0.999, 0.98, step=0.001, decimals=3)
    seen = set()
    for tick in range(s._slider.maximum() + 1):
        s._slider.setValue(tick)
        seen.add(s.value())
    assert len(seen) == s._slider.maximum() + 1


def test_rapid_slider_stress_all_tabs() -> None:
    app = _get_app()
    win = MainWindow(str(DATA_DIR))

    # Tab 1: 100 rapid f1 changes
    for i in range(100):
        val = 1 + (i % 40)
        win.tab1.slider_f1.setValue(val)
        win.tab1._schedule_update()
    win.tab1._flush_update()
    _flush(app)

    f1 = win.tab1.slider_f1.value()
    n, x = s1_dtft.generate_signal(
        fs=100.0,
        N=int(win.tab1.slider_N.value()),
        f1=f1,
        f2=win.tab1.slider_f2.value(),
        a2=win.tab1.slider_a2.value(),
        noise_std=win.tab1.slider_noise.value(),
        seed=win.tab1._seed,
    )
    expected_X = s1_dtft.dtft(x, n, win.tab1._w)
    assert np.allclose(win.tab1._line_mag.get_ydata(), np.abs(expected_X))

    # Tab 2: 100 rapid M & a changes
    for i in range(100):
        win.tab2.slider_M.setValue(1 + (i % 21))
        win.tab2.slider_a.setValue(-1.1 + 0.02 * (i % 100))
        win.tab2._throttle.start()
    win.tab2._flush_update()
    _flush(app)

    M = int(win.tab2.slider_M.value())
    a = round(float(win.tab2.slider_a.value()), 2)
    _, exp_yt, _, _ = s2_conv.moving_average(win.tab2._x, M)
    exp_yd, _ = s2_conv.difference_equation(win.tab2._x, a)
    assert np.allclose(win.tab2._line_yt.get_ydata(), exp_yt)
    assert np.allclose(win.tab2._line_diff.get_ydata(), exp_yd)

    # Tab 3: 100 rapid amp changes
    for i in range(100):
        win.tab3.slider_amp.setValue(0.05 + 0.009 * i)
        win.tab3._throttle.start()
    win.tab3._flush_update()
    _flush(app)

    exp_noisy = s3_audio.add_interference(
        win._audio, win._fs, float(win.tab3.spin_freq.value()), float(win.tab3.slider_amp.value())
    )
    _, exp_sn = s3_audio.spectrum(exp_noisy, win._fs)
    assert np.allclose(win.tab3._line_snoisy.get_ydata(), exp_sn)

    # Tab 4: 100 rapid r changes
    for i in range(100):
        win.tab4.slider_r.setValue(0.80 + 0.0019 * i)
        win.tab4._throttle.start()
    win.tab4._flush_update()
    _flush(app)

    b, a_c = s4_filter.design_notch(
        float(win.tab4.spin_freq.value()), win._fs, float(win.tab4.slider_r.value())
    )
    exp_filt = s4_filter.apply_notch(win.tab4._noisy, b, a_c)
    _, exp_sf = s3_audio.spectrum(exp_filt, win._fs)
    assert np.allclose(win.tab4._line_filt.get_ydata(), exp_sf)

    # Tab 5: 100 rapid radius changes (full res on flush)
    for i in range(100):
        win.tab5.slider_radius.setValue(5 + (i % 60))
        win.tab5._throttle.start()
    win.tab5._flush_full_res()
    _flush(app)

    r5 = int(win.tab5.slider_radius.value())
    F5 = s5_img.fft_shifted(win._img)
    lp5 = s5_img.apply_mask(F5, s5_img.circular_mask(win._img.shape, r5, "low"))
    assert np.allclose(np.asarray(win.tab5._im_lp.get_array()), lp5)

    # Tab 6: 100 rapid u0 changes (full res on flush)
    for i in range(100):
        win.tab6.slider_u0.setValue(-40 + (i % 80))
        win.tab6._throttle.start()
    win.tab6._flush_full_res()
    _flush(app)

    u0 = int(win.tab6.slider_u0.value())
    v0 = int(win.tab6.slider_v0.value())
    amp6 = float(win.tab6.slider_amp.value())
    rad6 = int(win.tab6.slider_radius.value())
    nu = int(win.tab6.slider_notch_u.value())
    nv = int(win.tab6.slider_notch_v.value())
    noisy6 = s6_denoise.add_periodic_noise(win._img, u0, v0, amp6)
    mask6 = s6_denoise.notch_mask(win._img.shape, [(nu, nv), (-nu, -nv)], rad6)
    rest6 = s6_denoise.restore(noisy6, mask6)
    assert np.allclose(np.asarray(win.tab6._im_rest.get_array()), rest6)

    win.close()


def test_animation_final_frame_matches_core_and_toggle() -> None:
    app = _get_app()
    win = MainWindow(str(DATA_DIR))
    assert win.act_anim.isChecked() is True

    # Trigger an animated update on Tab 1 and wait for QVariantAnimation to finish
    win.tab1.slider_f1.setValue(17)
    win.tab1._flush_update()
    assert win.tab1._animator._anim.state() == QVariantAnimation.Running
    _flush(app, wait_anim=True)
    assert win.tab1._animator._anim.state() == QVariantAnimation.Stopped

    n, x = s1_dtft.generate_signal(
        fs=100.0, N=50, f1=17.0, f2=20.0, a2=0.5, noise_std=0.2, seed=0
    )
    exp_X = s1_dtft.dtft(x, n, win.tab1._w)
    assert np.allclose(win.tab1._line_mag.get_ydata(), np.abs(exp_X))

    # Disable animations via View > Animations and verify immediate exact update
    win.act_anim.trigger()
    assert win.act_anim.isChecked() is False
    win.tab5.slider_radius.setValue(45)
    win.tab5._flush_full_res()
    _flush(app, wait_anim=False)

    F5 = s5_img.fft_shifted(win._img)
    lp45 = s5_img.apply_mask(F5, s5_img.circular_mask(win._img.shape, 45, "low"))
    assert np.allclose(np.asarray(win.tab5._im_lp.get_array()), lp45)

    win.close()
