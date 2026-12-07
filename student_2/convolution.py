"""Student 2: Linear convolution (time vs frequency domain) and first-order IIR difference equation."""


import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import lfilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from student_1.dtft import generate_signal

def convolution_and_systems(x, output, kernel=None):

    # 1. Validate Input Signal
    x = np.asarray(x, dtype=float)

    if x.ndim != 1 or len(x) == 0:
        raise ValueError("Input signal must be a non-empty 1D array.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Input signal contains invalid values.")

    # 2. Moving Average Filter / Impulse Response
    h = np.ones(5) / 5 if kernel is None else np.asarray(kernel, dtype=float)

    if h.ndim != 1 or len(h) == 0:
        raise ValueError("Kernel must be a non-empty 1D array.")

    if not np.all(np.isfinite(h)):
        raise ValueError("Kernel contains invalid values.")

    print("Impulse Response h[n]:", h)

    # 3. Time Domain Linear Convolution (Scratch)
    # y_time = np.zeros(len(x) + len(h) - 1)

    # for n in range(len(y_time)):
    #     for k in range(len(h)):
    #         if 0 <= n - k < len(x):
    #             y_time[n] += h[k] * x[n - k] 
    y_time = np.convolve(x, h, mode="full")

    # 4. Frequency Domain Convolution (FFT)
    # Zero-padding ensures Linear Convolution
    length = len(x) + len(h) - 1

    X = np.fft.rfft(x, n=length)
    H = np.fft.rfft(h, n=length)

    y_freq = np.fft.irfft(X * H, n=length)

    # 5. Compare Both Convolution Results
    error = np.max(np.abs(y_time - y_freq))
    match = np.allclose(y_time, y_freq)

    print("\nConvolution Comparison")
    print("Time Domain Result:", y_time)
    print("Frequency Domain Result:", y_freq)
    print("Maximum Error:", error)
    print("Results Match:", match)

    # 6. First-Order Difference Equation
    # y[n] = 0.20*x[n] + 0.80*y[n-1]

    b = 0.20
    a = 0.80

    # y_recursive = np.zeros(len(x))

    # for n in range(len(x)):
    #     if n == 0:
    #         y_recursive[n] = b * x[n]
    #     else:
    #         y_recursive[n] = (
    #             b * x[n] + a * y_recursive[n - 1]
    #         )
    y_recursive = lfilter([b], [1, -a], x)

    # 7. Stability Test
    is_stable = abs(a) < 1

    print("\nDifference Equation")
    print(f"Equation: y[n] = {b}x[n] + {a}y[n-1]")
    print("Recursive Output:", y_recursive)
    print("System Stable:", is_stable)

    # 8. Plot Results
    fig, axes = plt.subplots(
        2, 1,
        figsize=(9, 6),
        layout="constrained"
    )

    axes[0].plot(x, color="0.7", label="Input")
    axes[0].plot(y_time, label="Linear Convolution")
    axes[0].plot(y_freq, "--", label="FFT Multiplication")

    title = (
        "5-Point Moving Average"
        if kernel is None
        else f"Custom Kernel ({len(h)} taps)"
    )

    axes[0].set_title(
        f"{title}: Maximum Error = {error:.2e}"
    )

    axes[1].plot(x, color="0.7", label="Input")
    axes[1].plot(
        y_recursive,
        label="First-Order Difference Equation"
    )

    axes[1].set_title(
        f"Difference Equation: y[n] = {b}x[n] + {a}y[n-1]"
    )

    for ax in axes:
        ax.set(xlabel="Sample n", ylabel="Amplitude")
        ax.legend()
        ax.grid(True)

    # 9. Save Plot
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    fig.savefig(output / "02_convolution.png", dpi=150)
    plt.close(fig)

    return error, y_time
if __name__ == "__main__":

    n, x = generate_signal()

    error, y_time = convolution_and_systems(
        x,
        output="outputs"
    )
