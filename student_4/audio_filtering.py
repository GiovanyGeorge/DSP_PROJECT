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


def check_stability(a: np.ndarray) -> tuple[bool, float]:
    """Check causal-IIR stability: all poles must lie strictly inside the unit circle.

    Math:
        poles = roots(A(z));  stable  <=>  max_k |p_k| < 1
    Returns (is_stable, max_pole_radius).
    """
    poles = np.roots(a)
    max_radius = float(np.max(np.abs(poles))) if len(poles) > 0 else 0.0
    return bool(max_radius < 1.0), max_radius


def attenuation_db(
    before: np.ndarray,
    after: np.ndarray,
    fs: int,
    f_int: float,
    half_width: float = 2.0,
) -> float:
    """Measure how much the interference peak was reduced, in dB.

    Math:
        P_before = max |X_before(f)|  for |f - f_int| <= half_width
        P_after  = max |X_after(f)|   for |f - f_int| <= half_width
        attenuation = 20 * log10(P_before / P_after)
    """
    f, s_before = spectrum(before, fs)
    _, s_after = spectrum(after, fs)
    band = np.abs(f - f_int) <= half_width
    if not np.any(band):
        band = np.zeros_like(f, dtype=bool)
        band[int(np.argmin(np.abs(f - f_int)))] = True
    p_before = max(float(np.max(s_before[band])), 1e-12)
    p_after = max(float(np.max(s_after[band])), 1e-12)
    return float(20.0 * np.log10(p_before / p_after))


def plot_filter_analysis(
    b: np.ndarray, a: np.ndarray, fs: int, f_int: float
) -> plt.Figure:
    """Build a figure with the notch frequency response and the pole-zero plot.

    Panels: (1) magnitude response in dB, (2) pole-zero plot on the unit circle,
    (3) zoom around the poles/zeros (they sit very close to z = 1 when f_int << fs).
    """
    f, mag_db = freq_response(b, a, fs, worN=65536)
    zeros, poles = pole_zero(b, a)

    fig = plt.figure("Student 4 - Filter analysis")

    plt.subplot(2, 1, 1)
    plt.plot(f, mag_db)
    plt.axvline(f_int, color="r", linestyle="--", label=f"{f_int:g} Hz")
    plt.xlim(0, 500)
    plt.ylim(-80, 5)
    plt.title("Notch filter magnitude response")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    for idx, zoom in ((3, False), (4, True)):
        ax = plt.subplot(2, 2, idx)
        ax.plot(np.cos(theta), np.sin(theta), "k", linewidth=0.8)
        ax.plot(zeros.real, zeros.imag, "o", markerfacecolor="none", label="zeros")
        ax.plot(poles.real, poles.imag, "x", label="poles")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.axvline(0, color="gray", linewidth=0.5)
        ax.set_xlabel("Real")
        ax.set_ylabel("Imag")
        if zoom:
            pts = np.concatenate([zeros, poles])
            x_pad = max(0.02, 0.5 * (np.max(pts.real) - np.min(pts.real)))
            y_pad = max(0.01, 2.0 * np.max(np.abs(pts.imag)))
            ax.set_xlim(np.min(pts.real) - x_pad, np.max(pts.real) + x_pad)
            ax.set_ylim(-y_pad, y_pad)
            ax.set_title("Pole-zero (zoom near z = 1)")
        else:
            ax.set_aspect("equal", adjustable="box")
            ax.set_title("Pole-zero plot")
            ax.legend(loc="upper left", fontsize=7)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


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


def run(
    show: bool = True,
    *,
    interference_hz: float = 50.0,
    r: float = 0.98,
) -> None:
    """Execute Student 4's notch filtering, print coefficients and metrics, save WAV and plots."""
    ensure_output_dirs()
    fs, audio = load_audio(DATA_DIR / "audio.wav")
    noisy = add_interference(audio, fs, f_int=interference_hz, amp=0.3)

    b, a = design_notch(interference_hz, fs, r)
    print("Notch coefficients  b =", np.round(b, 4), " a =", np.round(a, 4))

    zeros, poles = pole_zero(b, a)
    stable, max_radius = check_stability(a)
    print(f"Zeros |z| = {np.round(np.abs(zeros), 4)}  Poles |p| = {np.round(np.abs(poles), 4)}")
    print(f"Stability: {'STABLE' if stable else 'UNSTABLE'} (max pole radius = {max_radius:.4f})")

    filtered = apply_notch(noisy, b, a)
    out_wav = OUTPUTS_DIR / "filtered_audio.wav"
    noisy_wav = OUTPUTS_DIR / "noisy_audio.wav"
    save_wav(out_wav, fs, filtered)
    save_wav(noisy_wav, fs, noisy)

    att = attenuation_db(noisy, filtered, fs, interference_hz)
    print(f"Interference at {interference_hz:g} Hz reduced by {att:.1f} dB")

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

    fig_analysis = plot_filter_analysis(b, a, fs, interference_hz)
    fig_analysis.savefig(
        PLOTS_DIR / "student_4_filter_analysis.png", dpi=150, bbox_inches="tight"
    )

    if show:
        plt.show()
    else:
        plt.close(fig)
        plt.close(fig_analysis)


if __name__ == "__main__":
    run()
