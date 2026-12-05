"""Student 3: Audio loading, sinusoidal interference injection, and spectrum analysis."""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile
from scipy.io.wavfile import WavFileWarning

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR, PLOTS_DIR, ensure_output_dirs


def synthetic_audio() -> tuple[int, np.ndarray]:
    """Generate a fallback two-tone synthetic audio signal at 8000 Hz.

    Math:
        x(t) = (sin(2 * pi * 300 * t) + 0.5 * sin(2 * pi * 1200 * t)) / max(|.|)
    """
    fs = 8000
    t0 = np.arange(2 * fs) / fs
    audio = np.sin(2.0 * np.pi * 300.0 * t0) + 0.5 * np.sin(2.0 * np.pi * 1200.0 * t0)
    audio = audio / np.max(np.abs(audio))
    return fs, audio


def load_audio(path: str | Path | None) -> tuple[int, np.ndarray]:
    """Load a WAV file, convert stereo to mono, and normalize to [-1, 1].

    Math:
        x_norm[n] = x[n] / max_k(|x[k]|)
    Falls back to synthetic_audio() if path is None or does not exist.
    """
    if not path or not os.path.exists(path):
        return synthetic_audio()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WavFileWarning)
        fs, audio = wavfile.read(str(path))
    audio = audio.astype(float)
    if audio.ndim > 1:
        audio = audio[:, 0]
    max_abs = np.max(np.abs(audio)) if len(audio) > 0 else 0.0
    if max_abs > 0:
        audio = audio / max_abs
    return int(fs), audio


def add_interference(
    audio: np.ndarray, fs: int, f_int: float, amp: float
) -> np.ndarray:
    """Add a sinusoidal interference tone at f_int Hz with amplitude amp.

    Math:
        x_noisy[n] = x[n] + amp * sin(2 * pi * f_int * n / fs)
    """
    t = np.arange(len(audio)) / fs
    return audio + amp * np.sin(2.0 * np.pi * f_int * t)


def spectrum(sig: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute the single-sided magnitude spectrum via real FFT.

    Math:
        S[k] = |sum_{n=0}^{N-1} sig[n] * exp(-j * 2 * pi * k * n / N)|,  0 <= k <= N // 2
        f[k] = k * fs / N
    """
    freqs = np.fft.rfftfreq(len(sig), 1.0 / fs)
    mag = np.abs(np.fft.rfft(sig))
    return freqs, mag


def detect_interference(
    S_clean: np.ndarray, S_noisy: np.ndarray, freqs: np.ndarray
) -> float:
    """Detect the dominant interference frequency as the maximum spectral growth.

    Math:
        f_det = freqs[argmax_k (S_noisy[k] - S_clean[k])]
    """
    return float(freqs[np.argmax(S_noisy - S_clean)])


def run(show: bool = True) -> None:
    """Execute Student 3's audio spectrum analysis, print key metrics, and save plot."""
    ensure_output_dirs()
    fs, audio = load_audio(DATA_DIR / "audio.wav")
    interference_hz = 50.0
    t = np.arange(len(audio)) / fs
    noisy = add_interference(audio, fs, f_int=interference_hz, amp=0.3)

    f, S_clean = spectrum(audio, fs)
    _, S_noisy = spectrum(noisy, fs)
    found = detect_interference(S_clean, S_noisy, f)
    print(f"Fs = {fs} Hz, Nyquist = {fs / 2} Hz, interference found at {found:.1f} Hz")

    fig = plt.figure("Student 3 - Audio analysis")
    plt.subplot(2, 2, 1)
    plt.plot(t, audio)
    plt.title("Clean waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.subplot(2, 2, 2)
    plt.plot(t, noisy)
    plt.title("Noisy waveform")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude")
    plt.subplot(2, 2, 3)
    plt.plot(f, S_clean)
    plt.xlim(0, 500)
    plt.title("Clean spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.subplot(2, 2, 4)
    plt.plot(f, S_noisy)
    plt.xlim(0, 500)
    plt.title("Noisy spectrum")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude")
    plt.tight_layout()

    fig.savefig(PLOTS_DIR / "student_3_audio_analysis.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run()
