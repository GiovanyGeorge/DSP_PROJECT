# DSP Project: Signal, Audio, and Image Processing

A modular Digital Signal Processing (DSP) course project organized into six standalone per-student Python modules, a shared PyQt5 desktop GUI, and an automated test suite. It covers 1D DTFT spectral analysis, linear convolution and IIR difference equations, audio interference detection and notch filtering, and 2D Fourier image filtering and periodic noise removal.

## Team

| Student | Topic | Name |
| :--- | :--- | :--- |
| Student 1 | Mathematical Signal and DTFT | |
| Student 2 | Linear Convolution and Difference Equation | |
| Student 3 | Audio Analysis and Interference Detection | |
| Student 4 | Second-Order IIR Notch Audio Filtering | |
| Student 5 | 2D Fourier Transform and Image Filtering | |
| Student 6 | Periodic Noise Removal and Quality Metrics | |

## Project Structure

```text
dsp_project/
├── common.py                       # Shared project paths and output directory helper
├── run_all.py                      # Single entry point to run Students 1-6 in order
├── requirements.txt                # Python package dependencies
├── README.md                       # Project documentation
├── data/                           # Input media assets
│   ├── audio.wav                   # Input audio sample (44100 Hz)
│   └── image.png                   # Input grayscale/color test image (414x500)
├── student_1/                      # Student 1 module
│   ├── __init__.py
│   └── dtft.py                     # Two-tone noisy signal and vectorized DTFT
├── student_2/                      # Student 2 module
│   ├── __init__.py
│   └── convolution.py              # Moving-average convolution and 1st-order IIR system
├── student_3/                      # Student 3 module
│   ├── __init__.py
│   └── audio_analysis.py           # WAV loading, interference injection, rfft detection
├── student_4/                      # Student 4 module
│   ├── __init__.py
│   └── audio_filtering.py          # 2nd-order IIR notch filter design and WAV export
├── student_5/                      # Student 5 module
│   ├── __init__.py
│   └── image_filtering.py          # Centered 2D FFT and ideal circular LP/HP masks
├── student_6/                      # Student 6 module
│   ├── __init__.py
│   └── image_denoising.py          # 2D notch-reject denoising and MSE/PSNR metrics
├── gui/                            # Interactive PyQt5 desktop application
│   ├── __init__.py
│   ├── main.py                     # GUI entry point
│   └── ui/                         # Main window, styles, shared widgets, 6 tab views
├── outputs/                        # Generated deliverables
│   ├── filtered_audio.wav          # Notch-filtered audio (Student 4)
│   ├── noisy_audio.wav             # Noisy audio for listening comparison (Student 4)
│   ├── restored_image.png          # Denoised image (Student 6)
│   └── plots/                      # Saved PNG figures (Students 1-6)
└── tests/                          # Automated unit and UI stress tests
    ├── test_core.py                # Core DSP algorithm verification
    └── test_ui_stress.py           # GUI slider, worker, and animation tests
```

## Installation

Requires Python 3.10+ (tested on Python 3.11.9). Install dependencies from the project root:

```bash
pip install -r requirements.txt
```

Main libraries (`requirements.txt`): `PyQt5`, `numpy`, `scipy`, `matplotlib`, `opencv-python`, `pytest`.

## How to Run

Run the complete project (Students 1-6) in one command:

```bash
python run_all.py
```

Or run individual modules from the project root:

```bash
python student_1/dtft.py
python student_2/convolution.py
python student_3/audio_analysis.py
python student_4/audio_filtering.py
python student_5/image_filtering.py
python student_6/image_denoising.py
```

Start the interactive GUI:

```bash
python -m gui.main
```

Run the test suite:

```bash
python -m pytest tests/ -v
```

## Part Descriptions

### Student 1: Mathematical Signal and DTFT (`student_1/dtft.py`)

Generates a `N = 50` sample signal at `fs = 100.0 Hz` containing `f1 = 5.0 Hz` (amplitude `1.0`), `f2 = 20.0 Hz` (amplitude `0.5`), and white Gaussian noise (`noise_std = 0.2`, `seed = 0`), then evaluates the DTFT over 400 points in `[-pi, pi]`.

```text
x[n] = sin(2*pi*f1*n/fs) + 0.5*sin(2*pi*f2*n/fs) + w[n]
X(w) = sum_{n=0}^{N-1} x[n] * exp(-j*w*n)
```

- **Result:** `N=50, fs=100.0 Hz, peak |X(w)|=25.49 at w=-0.307 rad/sample (~4.9 Hz)`.
- **Concept:** Finite windowing (`N = 50`) causes spectral leakage and limits frequency resolution to `2*pi/N` rad/sample (`fs/N = 2.0 Hz`).

### Student 2: Convolution and Difference Equation (`student_2/convolution.py`)

Applies an `M = 5` point moving average to Student 1's signal via both direct linear convolution (`np.convolve`) and zero-padded FFT multiplication (`N = len(x) + len(h) - 1 = 54`), and evaluates a first-order IIR difference equation with `a = 0.9`.

```text
y_conv[n] = (x * h)[n] = Re(IFFT_N(FFT_N(x) * FFT_N(h))),  h[n] = 1/M
y_iir[n]  = a*y_iir[n-1] + x[n],  H(z) = 1 / (1 - a*z^{-1})
```

- **Result:** `Convolution: time vs frequency match: True`; `Difference equation (a=0.9): BIBO stable = True`.
- **Concept:** Zero-padding to `len(x) + len(h) - 1` prevents circular wrap-around aliasing so FFT multiplication equals linear convolution; the IIR system is BIBO stable iff `|a| < 1`.

### Student 3: Audio Analysis (`student_3/audio_analysis.py`)

Loads `data/audio.wav` as normalized mono `[-1, 1]`, injects a `50.0 Hz` sinusoid with amplitude `0.3`, computes single-sided `rfft` magnitude spectra, and detects the interference by maximum spectral growth.

```text
S[k] = |rfft(x)[k]|,  f_det = freqs[argmax_k (S_noisy[k] - S_clean[k])]
```

- **Result:** `Fs = 44100 Hz, Nyquist = 22050.0 Hz, interference found at 50.0 Hz`.
- **Concept:** Real signals have conjugate-symmetric spectra, so `rfft` captures all frequencies up to the Nyquist limit `fs / 2`.

### Student 4: Second-Order IIR Notch Filter (`student_4/audio_filtering.py`)

Designs a second-order IIR notch filter at `f_int = 50.0 Hz` (`fs = 44100 Hz`) with pole radius `r = 0.98`, filters the noisy audio using `scipy.signal.lfilter`, and writes a clipping-safe 16-bit PCM WAV.

```text
w0 = 2*pi*f_int/fs
H(z) = (1 - 2*cos(w0)*z^{-1} + z^{-2}) / (1 - 2*r*cos(w0)*z^{-1} + r^2*z^{-2})
```

- **Result:** `Notch coefficients  b = [ 1.     -1.9999  1.    ]  a = [ 1.     -1.96    0.9604]`.
- **Concept:** Zeros on the unit circle at `exp(+/- j*w0)` cancel `50 Hz`, while poles at `r*exp(+/- j*w0)` (`r < 1`) keep the filter stable and narrow the notch as `r -> 1`.

### Student 5: 2D Fourier and Image Filtering (`student_5/image_filtering.py`)

Loads `data/image.png` as float64 grayscale, computes the centered 2D FFT (`fftshift`), visualizes `log(1 + |F|)`, and applies ideal circular low-pass and high-pass masks with `radius = 30 px`.

```text
D(u,v) = sqrt((u - cx)^2 + (v - cy)^2)
H_LP(u,v) = 1 if D <= R else 0,  H_HP = 1 - H_LP,  I_out = |IFFT2(ifftshift(F * H))|
```

- **Result:** `shape=(414, 500), cutoff radius=30 px`.
- **Concept:** Ideal circular masks have sharp frequency cutoffs whose spatial impulse response is a `jinc` function, causing ringing artifacts around sharp edges.

### Student 6: Periodic Noise Removal (`student_6/image_denoising.py`)

Adds 2D sinusoidal noise (`u0 = 20, v0 = 20`, `amp = 40.0`) to `data/image.png`, removes the symmetric spectral peaks with a 2D notch-reject mask (`radius = 5.0 px`), and evaluates MSE and PSNR.

```text
I_noisy(y,x) = I(y,x) + amp*sin(2*pi*(u0*x/W + v0*y/H))
MSE = mean((p - q)^2),  PSNR = 10*log10(255^2 / MSE)
```

- **Result:** `Noisy: MSE = 800.00, PSNR = 19.10 dB`; `Restored: MSE = 26.38, PSNR = 33.92 dB`.
- **Concept:** By Euler's formula, a real 2D sinusoid decomposes into two complex exponentials at `+(u0, v0)` and `-(u0, v0)`, appearing as symmetric conjugate dots in the centered spectrum.

## GUI

Launch with `python -m gui.main`. The window provides six tabs (`1 - DTFT`, `2 - Convolution`, `3 - Audio Analysis`, `4 - Notch Filter`, `5 - Image Filtering`, `6 - Image Denoising`) with live parameter sliders, spinboxes, checkboxes, `File` menu loaders for custom WAV/images and figure export, and a `View` menu for Dark/Light theme and animations. Tabs 3 and 4 include `AudioPlayerWidget` (`QSoundEffect`) for Clean, Noisy, and Filtered playback plus WAV export. All tabs call the same `student_1`–`student_6` functions directly, so numerical results match the CLI scripts.

## Reproducibility

Random Gaussian noise in `student_1/dtft.py` uses a fixed `np.random.RandomState(0)` (`seed=0`), ensuring identical signal values, DTFT peaks, and convolution outputs across runs.

## Outputs

| File | Description | Created By |
| :--- | :--- | :--- |
| `outputs/plots/student_1_dtft.png` | Signal, DTFT magnitude, and phase plot | Student 1 |
| `outputs/plots/student_2_convolution.png` | Input, moving-average comparison, and IIR output | Student 2 |
| `outputs/plots/student_3_audio_analysis.png` | Clean/noisy waveforms and spectra | Student 3 |
| `outputs/plots/student_4_audio_filtering.png` | Audio spectrum before and after notch filtering | Student 4 |
| `outputs/filtered_audio.wav` | Normalized 16-bit PCM filtered audio | Student 4 |
| `outputs/noisy_audio.wav` | Normalized 16-bit PCM noisy audio (for listening comparison) | Student 4 |
| `outputs/plots/student_5_image_filtering.png` | Original, 2D log spectrum, low-pass, high-pass | Student 5 |
| `outputs/plots/student_6_image_denoising.png` | Original, noisy, restored, spectrum, mask, error | Student 6 |
| `outputs/restored_image.png` | Denoised grayscale image | Student 6 |
