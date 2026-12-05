"""Run the complete DSP project (Students 1-6) in order and save all outputs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from student_1 import dtft as student_1
from student_2 import convolution as student_2
from student_3 import audio_analysis as student_3
from student_4 import audio_filtering as student_4
from student_5 import image_filtering as student_5
from student_6 import image_denoising as student_6


def main(show: bool = True) -> None:
    """Execute all six student modules sequentially."""
    modules = [
        ("Student 1", student_1),
        ("Student 2", student_2),
        ("Student 3", student_3),
        ("Student 4", student_4),
        ("Student 5", student_5),
        ("Student 6", student_6),
    ]
    for label, mod in modules:
        print(f"\n=== {label} ===")
        mod.run(show=show)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run all 6 DSP student modules.")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save all plots and outputs without opening interactive figure windows.",
    )
    args = parser.parse_args()
    main(show=not args.no_show)
