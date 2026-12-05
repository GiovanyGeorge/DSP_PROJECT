"""Unit tests for per-student DSP modules."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile

# Allow running pytest from project root or tests/
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR
from student_1 import dtft as s1_dtft
from student_2 import convolution as s2_conv
from student_3 import audio_analysis as s3_audio
from student_4 import audio_filtering as s4_filter
from student_5 import image_filtering as s5_img
from student_6 import image_denoising as s6_denoise


def test_dtft_vectorized_matches_loop() -> None:
    n, x = s1_dtft.generate_signal()
    w = np.linspace(-np.pi, np.pi, 400)
    X_vec = s1_dtft.dtft(x, n, w)

    X_loop = np.zeros(len(w), dtype=complex)
    for k in range(len(w)):
        for i in range(len(n)):
            X_loop[k] += x[i] * np.exp(-1j * w[k] * n[i])

    assert np.allclose(X_vec, X_loop)


def test_convolution_time_equals_frequency() -> None:
    _, x = s1_dtft.generate_signal()
    _, y_time, y_freq, match = s2_conv.moving_average(x, M=5)
    assert match is True
    assert np.allclose(y_time, y_freq)


def test_difference_equation_stability() -> None:
    _, x = s1_dtft.generate_signal()
    _, stable = s2_conv.difference_equation(x, a=0.9)
    _, unstable = s2_conv.difference_equation(x, a=1.05)
    assert stable is True
    assert unstable is False


def test_notch_filter_attenuation_and_passband() -> None:
    fs = 8000
    f_notch = 50.0
    b, a = s4_filter.design_notch(f_int=f_notch, fs=fs, r=0.98)
    freqs, mag_db = s4_filter.freq_response(b, a, fs, worN=16384)

    # Attenuation at target notch frequency > 40 dB
    idx_notch = int(np.argmin(np.abs(freqs - f_notch)))
    assert mag_db[idx_notch] < -40.0

    # Passband at 300 Hz within 1 dB
    idx_300 = int(np.argmin(np.abs(freqs - 300.0)))
    assert abs(mag_db[idx_300]) < 1.0


def test_detect_interference_within_1hz() -> None:
    fs, sig = s3_audio.load_audio(DATA_DIR / "audio.wav")
    f_int = 50.0
    noisy = s3_audio.add_interference(sig, fs, f_int=f_int, amp=0.3)
    freqs, s_clean = s3_audio.spectrum(sig, fs)
    _, s_noisy = s3_audio.spectrum(noisy, fs)
    detected = s3_audio.detect_interference(s_clean, s_noisy, freqs)
    assert abs(detected - f_int) <= 1.0


def test_image_denoise_improves_psnr() -> None:
    img = s5_img.load_image(DATA_DIR / "image.png")
    u0, v0, amp = 20, 20, 40.0
    noisy = s6_denoise.add_periodic_noise(img, u0=u0, v0=v0, amp=amp)
    mask = s6_denoise.notch_mask(img.shape, [(u0, v0), (-u0, -v0)], radius=5)
    restored = s6_denoise.restore(noisy, mask)

    psnr_noisy = s6_denoise.psnr(img, noisy)
    psnr_restored = s6_denoise.psnr(img, restored)
    assert psnr_restored > psnr_noisy


def test_auto_detect_noise_peaks() -> None:
    img = s5_img.load_image(None)
    noisy = s6_denoise.add_periodic_noise(img, u0=20, v0=-15, amp=40.0)
    Fn = s5_img.fft_shifted(noisy)
    peaks = s6_denoise.auto_detect_noise_peaks(Fn, exclude_dc_radius=10, k=1)
    assert (20, -15) in peaks or (-20, 15) in peaks
    assert len(peaks) == 2


def test_save_wav_no_clipping(tmp_path: Path) -> None:
    fs = 8000
    t = np.arange(fs) / fs
    # Signal exceeding [-1, 1] that would clip without normalization
    sig = 2.5 * np.sin(2 * np.pi * 440 * t)
    out_path = tmp_path / "out.wav"
    s4_filter.save_wav(out_path, fs, sig)

    read_fs, data = wavfile.read(str(out_path))
    assert read_fs == fs
    assert data.dtype == np.int16
    assert np.max(np.abs(data)) == 32767


def test_metrics_zero_mse_returns_inf_psnr() -> None:
    arr = np.ones((16, 16), dtype=float) * 128.0
    assert s6_denoise.mse(arr, arr) == 0.0
    assert s6_denoise.psnr(arr, arr) == float("inf")
