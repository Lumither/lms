"""Whether recordings describe the same staged performance."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lms.frames import Frames
from lms.workspace.digests import file_digest

MOTION = ("head", "tail", "matrix", "world", "bones", "deltas", "frames")


def same_motion(simulated_from: Path | None, digest: str, current: Path) -> bool:
    """Whether a run simulated from the recording with this digest fits a scene that uses `current`.

    Recordings made by different exporter versions can differ as files and agree in every bone and frame.
    That is only known while the run's own recording is still at `simulated_from`."""
    if file_digest(current) == digest:
        return True
    if simulated_from is None or not simulated_from.is_file() or file_digest(simulated_from) != digest:
        return False
    with np.load(simulated_from) as a, np.load(current) as b:
        return all(np.array_equal(a[name], b[name]) for name in MOTION)


def common_frames(rig_motion: Path, surface: Path) -> Frames:
    """Frames of a rig and a surface recording. Raises ValueError if they differ in frames or placement."""
    with np.load(rig_motion) as rig, np.load(surface) as skin:
        frames, world = rig["frames"], rig["world"].astype(np.float64)
        if not np.array_equal(frames, skin["frames"]):
            raise ValueError("The rig and surface recordings cover different frames")
        if not np.allclose(world, skin["world"].astype(np.float64), rtol=0, atol=1e-6):
            raise ValueError("The rig and surface recordings were staged differently")
        return Frames(int(frames[0]), int(frames[-1]))
