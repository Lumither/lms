"""The local recordings tests read, and decorators that skip without them."""

import unittest
from pathlib import Path

from lms.assets import PatchworkStaccato, YYB10th
from lms.frames import Frames
from lms.motion.recording import Recording
from lms.physics.contact import body_fields
from lms.preparation.clip_files import ClipFiles


def _recording() -> Recording | None:
    try:
        return ClipFiles(YYB10th, PatchworkStaccato).recording()
    except (FileNotFoundError, ValueError):
        return None


_found = _recording()
have_recordings = unittest.skipIf(_found is None, "recordings missing (uv run lms prepare-clip yyb-10th patchwork-staccato)")
have_grid = unittest.skipUnless(body_fields.GRID.exists(), "fitted grid missing (uv run python -m experiments.fit_body_fields grid)")
# Placeholders without recordings: every test that reads them is skipped.
RECORDING = _found or Recording(Path("missing"), Path("missing"))
RIG_RECORDING, SURFACE_RECORDING = RECORDING.rig_motion, RECORDING.surface or Path("missing")
SHORT = Frames(2516, 2530)
FAST = ["compensate=0", "settle=2", "hair=false"]  # short windows: no rest compensation
