"""Student 4: Second-order IIR notch filter design, analysis, and audio filtering."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.signal import freqz, lfilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR, OUTPUTS_DIR, PLOTS_DIR, ensure_output_dirs
from student_3.audio_analysis import add_interference, load_audio, spectrum


def design_notch(
    f_int: float, fs: int, r: float
) -> tuple[np.ndarray, np.ndarray]:
    """Design a second-order IIR notch filter.

    Math:
        w0 = 2 * pi * f_int / fs
        H(z) = (1 - 2 * cos(w0) * z^{-1} + z^{-2}) / (1 - 2 * r * cos(w0) * z^{-1} + r^2 * z^{-2})
        Zeros on the unit circle at exp(+/- j * w0); poles at r * exp(+/- j * w0).
    """
    w0 = 2.0 * np.pi * f_int / fs
    b = np.array([1.0, -2.0 * np.cos(w0), 1.0], dtype=float)
    a = np.array([1.0, -2.0 * r * np.cos(w0), r ** 2], dtype=float)
    return b, a


def apply_notch(
    noisy: np.ndarray, b: np.ndarray, a: np.ndarray
) -> np.ndarray:
    """Filter the noisy audio signal using the IIR difference equation.

    Math:
        y[n] = b[0]*x[n] + b[1]*x[n-1] + b[2]*x[n-2] - a[1]*y[n-1] - a[2]*y[n-2]
    """
    return lfilter(b, a, noisy)


def freq_response(
    b: np.ndarray, a: np.ndarray, fs: int, worN: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Compute filter frequency response (Hz, magnitude in dB).

    Math:
        H(e^{jw}) = B(e^{jw}) / A(e^{jw}),  f = w * fs / (2 * pi)
        |H(f)|_dB = 20 * log10(max(|H(e^{jw})|, 1e-12))
    """
    w, h = freqz(b, a, worN=worN)
    f = w * fs / (2.0 * np.pi)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    return f, mag_db


def pole_zero(
    b: np.ndarray, a: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Compute filter zeros and poles from numerator b and denominator a.

    Math:
        Zeros: roots of B(z) = b[0]*z^2 + b[1]*z + b[2] = 0
        Poles: roots of A(z) = a[0]*z^2 + a[1]*z + a[2] = 0
    """
    zeros = np.roots(b)
    poles = np.roots(a)
    return zeros, poles


def save_wav(path: str | Path, fs: int, sig: np.ndarray) -> None:
    """Normalize signal to [-1, 1] to prevent clipping, then save as 16-bit PCM WAV.

    Math:
        x_norm[n] = sig[n] / max(|sig|)  (if max(|sig|) > 0)
        pcm[n] = int16(x_norm[n] * 32767)
    """
    max_val = np.max(np.abs(sig)) if len(sig) > 0 else 0.0
    norm = sig / max_val if max_val > 0 else sig
    pcm = (norm * 32767.0).astype(np.int16)
    wavfile.write(str(path), int(fs), pcm)


def run(show: bool = True) -> None:
    """Execute Student 4's notch filtering, print coefficients, save WAV and plot."""
    ensure_output_dirs()
    fs, audio = load_audio(DATA_DIR / "audio.wav")
    interference_hz = 50.0
    r = 0.98
    noisy = add_interference(audio, fs, f_int=interference_hz, amp=0.3)

    b, a = design_notch(interference_hz, fs, r)
    print("Notch coefficients  b =", np.round(b, 4), " a =", np.round(a, 4))

    filtered = apply_notch(noisy, b, a)
    out_wav = OUTPUTS_DIR / "filtered_audio.wav"
    noisy_wav = OUTPUTS_DIR / "noisy_audio.wav"
    save_wav(out_wav, fs, filtered)
    save_wav(noisy_wav, fs, noisy)

    f, S_noisy = spectrum(noisy, fs)
    _, S_filt = spectrum(filtered, fs)

    fig = plt.figure("Student 4 - Notch filtering")
    plt.subplot(2, 1, 1)
    plt.plot(f, S_noisy)
    plt.xlim(0, 500)
    plt.title("Before notch")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.subplot(2, 1, 2)
    plt.plot(f, S_filt)
    plt.xlim(0, 500)
    plt.title("After notch")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.tight_layout()

    fig.savefig(PLOTS_DIR / "student_4_audio_filtering.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run()
