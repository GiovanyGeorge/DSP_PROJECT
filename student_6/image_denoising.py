"""Student 6: Periodic noise removal via 2D notch-reject filtering and MSE/PSNR evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common import DATA_DIR, OUTPUTS_DIR, PLOTS_DIR, ensure_output_dirs
from student_5.image_filtering import apply_mask, fft_shifted, load_image, log_spectrum


def add_periodic_noise(
    img: np.ndarray, u0: float, v0: float, amp: float
) -> np.ndarray:
    """Add 2D sinusoidal periodic noise at frequency (u0, v0) cycles per image.

    Math:
        I_noisy(y, x) = I(y, x) + amp * sin(2 * pi * (u0 * x / W + v0 * y / H))
    """
    rows, cols = img.shape
    Y, X = np.mgrid[:rows, :cols]
    return img + amp * np.sin(2.0 * np.pi * (u0 * X / cols + v0 * Y / rows))


def notch_mask(
    shape: tuple[int, int], peaks: list[tuple[int, int]], radius: float
) -> np.ndarray:
    """Create a 2D notch-reject mask (1 = keep, 0 = remove) around frequency offsets (u, v).

    Math:
        H(u, v) = 0 if (u - (cx + u_k))^2 + (v - (cy + v_k))^2 <= radius^2 for any peak k, else 1
    """
    rows, cols = shape
    Y, X = np.mgrid[:rows, :cols]
    cy, cx = rows // 2, cols // 2
    mask = np.ones((rows, cols), dtype=float)
    for u, v in peaks:
        px = cx + u
        py = cy + v
        mask[(X - px) ** 2 + (Y - py) ** 2 <= radius ** 2] = 0.0
    return mask


def auto_detect_noise_peaks(
    Fn: np.ndarray, exclude_dc_radius: int = 10, k: int = 1
) -> list[tuple[int, int]]:
    """Find the strongest k symmetric peak pairs (u, v) in shifted spectrum Fn outside DC.

    Math:
        (px, py) = argmax_{(x, y): dist(x, y; cx, cy) > exclude_dc_radius} |Fn(y, x)|
        Returns [(px - cx, py - cy), (-(px - cx), -(py - cy)), ...].
    """
    rows, cols = Fn.shape
    Y, X = np.mgrid[:rows, :cols]
    cy, cx = rows // 2, cols // 2
    mag = np.abs(Fn).copy()
    dist_dc = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2)
    mag[dist_dc <= exclude_dc_radius] = 0.0

    peaks: list[tuple[int, int]] = []
    for _ in range(k):
        py, px = np.unravel_index(np.argmax(mag), mag.shape)
        if mag[py, px] <= 0:
            break
        u = int(px - cx)
        v = int(py - cy)
        peaks.append((u, v))
        peaks.append((-u, -v))
        for su, sv in [(u, v), (-u, -v)]:
            sx, sy = cx + su, cy + sv
            mag[(X - sx) ** 2 + (Y - sy) ** 2 <= 5 ** 2] = 0.0
    return peaks


def restore(noisy_img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Restore an image by applying a notch-reject mask in the 2D FFT domain.

    Math:
        I_restored = |IFFT2(ifftshift(fftshift(FFT2(I_noisy)) * mask))|
    """
    Fn = fft_shifted(noisy_img)
    return apply_mask(Fn, mask)


def mse(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Mean Squared Error between two images.

    Math:
        MSE = (1 / (H * W)) * sum_{y, x} (p(y, x) - q(y, x))^2
    """
    return float(np.mean((p - q) ** 2))


def psnr(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) with max pixel value 255.

    Math:
        PSNR = 10 * log10(255^2 / MSE)  (inf if MSE == 0)
    """
    m = mse(p, q)
    if m == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / m))


def run(show: bool = True) -> None:
    """Execute Student 6's periodic noise removal, print MSE/PSNR, and save outputs."""
    ensure_output_dirs()
    img = load_image(DATA_DIR / "image.png")
    u0, v0 = 20, 20
    noisy_img = add_periodic_noise(img, u0=u0, v0=v0, amp=40.0)
    Fn = fft_shifted(noisy_img)

    mask = notch_mask(img.shape, [(u0, v0), (-u0, -v0)], radius=5.0)
    restored = restore(noisy_img, mask)

    print(
        f"Noisy    : MSE = {mse(img, noisy_img):8.2f}   PSNR = {psnr(img, noisy_img):6.2f} dB"
    )
    print(
        f"Restored : MSE = {mse(img, restored):8.2f}   PSNR = {psnr(img, restored):6.2f} dB"
    )

    restored_u8 = np.clip(np.round(restored), 0, 255).astype(np.uint8)
    cv2.imwrite(str(OUTPUTS_DIR / "restored_image.png"), restored_u8)

    fig = plt.figure("Student 6 - Notch denoising")
    plt.subplot(2, 3, 1)
    plt.imshow(img, cmap="gray")
    plt.title("Original")
    plt.subplot(2, 3, 2)
    plt.imshow(noisy_img, cmap="gray")
    plt.title("Noisy")
    plt.subplot(2, 3, 3)
    plt.imshow(restored, cmap="gray")
    plt.title("Restored")
    plt.subplot(2, 3, 4)
    plt.imshow(log_spectrum(Fn), cmap="gray")
    plt.title("Noisy spectrum")
    plt.subplot(2, 3, 5)
    plt.imshow(mask, cmap="gray")
    plt.title("Notch mask")
    plt.tight_layout()

    fig.savefig(PLOTS_DIR / "student_6_image_denoising.png", dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    run()
