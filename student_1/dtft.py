"""Student 1: Mathematical signal generation and Discrete-Time Fourier Transform (DTFT)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import PLOTS_DIR, ensure_output_dirs


def generate_signal(
    fs: float = 100.0,
    N: int = 50,
    f1: float = 5.0,
    f2: float = 20.0,
    a2: float = 0.5,
    noise_std: float = 0.2,
    seed: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a two-tone sinusoidal signal with additive white Gaussian noise.

    Math:
        x[n] = sin(2 * pi * f1 * n / fs) + a2 * sin(2 * pi * f2 * n / fs) + w[n]
        where n = 0, 1, ..., N - 1 and w[n] ~ N(0, noise_std^2).
    """
    n = np.arange(N)
    rng = np.random.RandomState(seed)
    noise = noise_std * rng.randn(len(n))
    x = (
        np.sin(2.0 * np.pi * f1 * n / fs)
        + a2 * np.sin(2.0 * np.pi * f2 * n / fs)
        + noise
    )
    return n, x


def dtft(x: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Compute the Discrete-Time Fourier Transform from its defining equation using loops.

    Math:
        X(w) = sum_{n} x[n] * exp(-j * w * n)
    """
    X = np.zeros(len(w), dtype=complex)
    for k in range(len(w)):
        for i in range(len(n)):
            X[k] += x[i] * np.exp(-1j * w[k] * n[i])
    return X


def dtft_vectorized(x: np.ndarray, n: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Vectorized DTFT helper (extra, matches the loop-based dtft)."""
    return np.exp(-1j * np.outer(w, n)) @ x


def run(show: bool = True) -> None:
    """Execute Student 1's DTFT analysis, print key metrics, and save plot."""
    ensure_output_dirs()
    fs1 = 100.0
    n, x = generate_signal(fs=fs1, N=50, f1=5.0, f2=20.0, a2=0.5, noise_std=0.2, seed=0)
    w = np.linspace(-np.pi, np.pi, 400)
    X = dtft(x, n, w)

    mag = np.abs(X)
    peak_idx = int(np.argmax(mag))
    peak_w = float(w[peak_idx])
    peak_hz = abs(peak_w) * fs1 / (2.0 * np.pi)
    print(
        f"Student 1 - DTFT: N={len(n)}, fs={fs1:.1f} Hz, "
        f"peak |X(w)|={mag[peak_idx]:.2f} at w={peak_w:.3f} rad/sample (~{peak_hz:.1f} Hz)"
    )

    fig = plt.figure("Student 1 - DTFT")
    plt.subplot(3, 1, 1)
    plt.stem(n, x)
    plt.title("Signal x[n]")
    plt.xlabel("Sample n")
    plt.ylabel("Amplitude")
    plt.subplot(3, 1, 2)
    plt.plot(w, mag)
    plt.title("DTFT magnitude")
    plt.xlabel("w (rad/sample)")
    plt.ylabel("|X(w)|")
    plt.subplot(3, 1, 3)
    plt.plot(w, np.angle(X))
    plt.title("DTFT phase")
    plt.xlabel("w (rad/sample)")
    plt.ylabel("Phase (rad)")
    plt.tight_layout()

    fig.savefig(PLOTS_DIR / "student_1_dtft.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run()
