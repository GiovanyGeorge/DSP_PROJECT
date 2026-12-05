"""Shared project-root paths and output directory helpers."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent
DATA_DIR: Path = PROJECT_ROOT / "data"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PLOTS_DIR: Path = OUTPUTS_DIR / "plots"


def ensure_output_dirs() -> None:
    """Create ``outputs/`` and ``outputs/plots/`` if they do not exist."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
