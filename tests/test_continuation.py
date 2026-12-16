"""Shortcuts to a state are exact: a saved checkpoint and a reused rest compensation change no bit."""

from __future__ import annotations

import unittest

import torch

from lms.frames import Frames
from lms.motion.rig import load_rig_motion
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.bones.simulation import simulate_bones
from lms.physics.contact.character_surface import CharacterSurface
from lms.physics.parameters import flatten
from lms.physics.presets import bone_lattice
from tests.recordings import RIG_RECORDING, SURFACE_RECORDING, have_recordings

FIRST, SAVED, LAST = 2580, 2590, 2596


@have_recordings
class Continuation(unittest.TestCase):
    def test_checkpoint_and_compensation_are_exact(self) -> None:
        base = bone_lattice()
        settings = flatten(base.replace(solver=base.solver.replace(compensation=1, settle=2, substeps=4, iterations=3)))
        motion, surface = load_rig_motion(RIG_RECORDING), CharacterSurface(SurfaceRecording.load(SURFACE_RECORDING))
        whole = simulate_bones(settings, motion, Frames(FIRST, LAST), surface=surface, checkpoint_every=10)
        reused = simulate_bones(settings, motion, Frames(FIRST, LAST), surface=surface, compensation=whole.compensation)
        self.assertTrue(torch.equal(whole.x, reused.x))
        resumed = simulate_bones(settings, motion, Frames(SAVED, LAST), surface=surface, compensation=whole.compensation,
                                 start_state=whole.checkpoints[SAVED])
        self.assertTrue(torch.equal(whole.x[SAVED - FIRST:], resumed.x))
        self.assertTrue(torch.equal(whole.orientations[SAVED - FIRST:], resumed.orientations))


if __name__ == "__main__":
    unittest.main()
