"""Student 2: Linear convolution (time vs frequency domain) and first-order IIR difference equation."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import PLOTS_DIR, ensure_output_dirs
from student_1.dtft import generate_signal


def moving_average(
    x: np.ndarray, M: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Apply an M-point moving-average filter in both time and frequency domains.

    Math:
        h[n] = 1 / M  for 0 <= n < M
        y_time[n] = (x * h)[n] = sum_{k=0}^{M-1} h[k] * x[n - k]
        Y(k) = FFT_N(x) * FFT_N(h),  N = len(x) + len(h) - 1
        y_freq[n] = Re(IFFT_N(Y(k)))
    """
    h = np.ones(M, dtype=float) / M
    y_time = np.convolve(x, h)
    N = len(x) + len(h) - 1
    y_freq = np.fft.ifft(np.fft.fft(x, N) * np.fft.fft(h, N)).real
    match = bool(np.allclose(y_time, y_freq))
    return h, y_time, y_freq, match


def difference_equation(x: np.ndarray, a: float) -> tuple[np.ndarray, bool]:
    """Evaluate the first-order IIR difference equation.

    Math:
        y[n] = a * y[n - 1] + x[n],  with y[-1] = 0
        Transfer function: H(z) = 1 / (1 - a * z^{-1}), pole at z = a.
        BIBO stable iff |a| < 1.
    """
    y = np.zeros(len(x), dtype=float)
    for i in range(len(x)):
        y[i] = x[i] + (a * y[i - 1] if i > 0 else 0.0)
    is_stable = bool(abs(a) < 1.0)
    return y, is_stable


def run(show: bool = True) -> None:
    """Execute Student 2's convolution & difference equation demo, print metrics, and save plot."""
    ensure_output_dirs()
    _, x = generate_signal()
    _, y_time, y_freq, match = moving_average(x, M=5)
    print("Convolution: time vs frequency match:", match)

    a_coef = 0.9
    y_diff, is_stable = difference_equation(x, a=a_coef)
    print(f"Difference equation (a={a_coef}): BIBO stable = {is_stable}")

    fig = plt.figure("Student 2 - Convolution")
    plt.subplot(3, 1, 1)
    plt.plot(x)
    plt.title("Input x[n]")
    plt.xlabel("Sample n")
    plt.ylabel("Amplitude")
    plt.subplot(3, 1, 2)
    plt.plot(y_time, label="time domain")
    plt.plot(y_freq, "--", label="freq domain")
    plt.legend()
    plt.title("Moving average output")
    plt.xlabel("Sample n")
    plt.ylabel("Amplitude")
    plt.subplot(3, 1, 3)
    plt.plot(y_diff)
    plt.title(f"y[n] = {a_coef}*y[n-1] + x[n]")
    plt.xlabel("Sample n")
    plt.ylabel("Amplitude")
    plt.tight_layout()

    fig.savefig(PLOTS_DIR / "student_2_convolution.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run()
