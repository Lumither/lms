"""Where the measurement of one frame is kept. Read by Blender, written by lms/metrics/frame_inspection.py."""

from __future__ import annotations

from pathlib import Path

from lms.engine.identity import measuring_code
from lms.workspace.paths import MEASUREMENTS


def result_path(run: Path, frame: int) -> Path:
    """One file per run, frame and version of the measuring code. A run's name already stands for its settings and inputs."""
    return MEASUREMENTS / "frames" / f"{run.stem}-{frame}-{measuring_code()}.npz"
