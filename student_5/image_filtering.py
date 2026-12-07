"""Student 5: 2D Fourier transform and ideal circular low-pass / high-pass image filtering."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR, PLOTS_DIR, ensure_output_dirs


def synthetic_image() -> np.ndarray:
    img = np.zeros((256, 256), np.uint8)
    img[64:192, 64:192] = 200
    cv2.circle(img, (128, 128), 40, 80, -1)
    return img.astype(float)


def load_image(path: str | Path | None) -> np.ndarray:
    if not path or not os.path.exists(path):
        return synthetic_image()

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not decode image file: {path}")
    return img.astype(float)


def fft_shifted(img: np.ndarray) -> np.ndarray:
   
    return np.fft.fftshift(np.fft.fft2(img))


def log_spectrum(F: np.ndarray) -> np.ndarray:
    
    return np.log(1.0 + np.abs(F))


def circular_mask(
    shape: tuple[int, int], radius: float, kind: str = "low"
) -> np.ndarray:
    
    rows, cols = shape
    Y, X = np.mgrid[:rows, :cols]
    cy, cx = rows // 2, cols // 2
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    lowpass = (dist <= radius).astype(float)
    if kind == "low":
        return lowpass
    if kind == "high":
        return 1.0 - lowpass
    raise ValueError(f"Unknown mask kind: {kind!r}. Expected 'low' or 'high'.")


def apply_mask(F: np.ndarray, mask: np.ndarray) -> np.ndarray:
    
    
    return np.abs(np.fft.ifft2(np.fft.ifftshift(F * mask)))


def run(show: bool = True) -> None:
    
    ensure_output_dirs()
    img = load_image(DATA_DIR / "image.png")
    F = fft_shifted(img)
    log_spec = log_spectrum(F)

    radius = 30.0
    lowpass = circular_mask(img.shape, radius, kind="low")
    highpass = circular_mask(img.shape, radius, kind="high")
    img_lp = apply_mask(F, lowpass)
    img_hp = apply_mask(F, highpass)

    print(
        f"Student 5 - 2D FFT filtering: shape={img.shape}, cutoff radius={radius:.0f} px"
    )

    fig = plt.figure("Student 5 - Image filtering")
    plt.subplot(2, 2, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original")
    plt.subplot(2, 2, 2)
    plt.imshow(log_spec, cmap="gray")
    plt.title("2D spectrum")
    plt.subplot(2, 2, 3)
    plt.imshow(img_lp, cmap="gray")
    plt.title("Low-pass")
    plt.subplot(2, 2, 4)
    plt.imshow(img_hp, cmap="gray")
    plt.title("High-pass")
    plt.tight_layout()

    fig.savefig(PLOTS_DIR / "student_5_image_filtering.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run()
