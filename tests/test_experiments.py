"""The experiment API: what a plan may do, what a run is named by, and what failures leave behind."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import torch

from lms import Clip, Frames, Run, clip
from lms.assets import PatchworkStaccato, YYB10th
from lms.engine import bake
from lms.evaluation import launch
from lms.evaluation.request import Request
from lms.interop import npz
from lms.motion.rig import load_rig_motion
from lms.motion.skinning import to_world
from lms.motion.surface_recording import SurfaceRecording
from lms.physics import PlaceOnFirstPose, Solver, files
from lms.physics.bones.simulation import simulate_bones
from lms.physics.cloth import mesh_garment
from lms.physics.contact.character_surface import CharacterSurface
from lms.physics.parameters import flatten
from lms.physics.presets import bone_lattice, mesh_cloth
from lms.workspace.paths import REPOSITORY
from tests.recordings import FAST, RECORDING, RIG_RECORDING, SHORT, SURFACE_RECORDING, have_recordings

QUICK = Solver(start=PlaceOnFirstPose(), settle=2, compensation=0, substeps=4, iterations=3)


@have_recordings
class Plans(unittest.TestCase):
    def test_importing_and_planning_start_nothing(self) -> None:
        """In a fresh interpreter where starting a process is an error and Blender must stay unimported."""
        for study in ("body_contact", "skirt_resolution", "skirt_inspection"):
            script = ("import subprocess, sys, runpy\n"
                      "from lms import clip\nfrom lms.engine import bake\n"
                      "def refuse(*a, **k): raise AssertionError('a plan started work')\n"
                      "subprocess.Popen.__init__ = refuse; bake.bake = refuse; clip.bake = refuse\n"
                      f"sys.argv = ['{study}']\n"
                      f"runpy.run_module('experiments.{study}', run_name='__main__')\n"
                      "assert 'bpy' not in sys.modules\n")
            with self.subTest(study):
                done = subprocess.run((sys.executable, "-B", "-c", script), cwd=REPOSITORY, capture_output=True, text=True)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertIn("simulate 4590-4850, review 4650-4850", done.stdout)

    def test_identical_variants_are_refused(self) -> None:
        window, mesh = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(4650, 4660), mesh_cloth()
        with self.assertRaises(ValueError):
            window.plan({"a": mesh, "b": files.load("m08-mesh")})

    def test_warmup_stops_at_the_clip(self) -> None:
        whole = Clip.open(character=YYB10th, motion=PatchworkStaccato)
        self.assertEqual(whole.window(20, 30, warmup=60).simulated, Frames(0, 30))
        with self.assertRaises(ValueError):
            whole.window(7400, 7500)


@have_recordings
class Bakes(unittest.TestCase):
    """Real 10-frame bakes of the bone lattice in a temporary folder."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.sims = Path(folder.name) / "sims"
        patch = mock.patch.object(clip, "SIMULATIONS", self.sims)
        patch.start()
        self.addCleanup(patch.stop)
        self.clip = Clip.open(character=YYB10th, motion=PatchworkStaccato)
        self.settings = bone_lattice().replace(solver=QUICK)
        self.quiet = lambda line: None

    def test_review_ranges_share_one_simulation(self) -> None:
        first = self.clip.window(2596, 2600, warmup=10)
        run = first.bake(self.settings, log=self.quiet)
        other = self.clip.window(2590, 2600, warmup=4)
        again = other.bake(self.settings, log=self.quiet)
        self.assertEqual((run.reused, again.reused, run.path), (False, True, again.path))
        self.assertEqual(run.frames, Frames(2586, 2600))
        self.assertTrue(run.inputs_recorded)
        self.assertEqual(run.physics, self.settings)
        self.assertEqual(run.physics.differences(self.settings), [])

    def test_two_processes_may_bake_the_same_thing(self) -> None:
        script = ("import sys\nfrom pathlib import Path\nfrom unittest import mock\nfrom lms import Clip, clip\nfrom lms.assets import PatchworkStaccato, YYB10th\n"
                  "from lms.physics import PlaceOnFirstPose, Solver\nfrom lms.physics.presets import bone_lattice\n"
                  f"clip.SIMULATIONS = Path({str(self.sims)!r})\n"
                  f"run = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(2596, 2600).bake(bone_lattice().replace(solver=Solver(start=PlaceOnFirstPose(), settle=2, compensation=0, substeps=4, iterations=3)), log=lambda line: None)\n"
                  "print(run.path)")
        jobs = [subprocess.Popen((sys.executable, "-B", "-c", script), cwd=REPOSITORY, stdout=subprocess.PIPE, text=True) for _ in range(2)]
        paths = {job.communicate()[0].strip() for job in jobs}
        self.assertEqual([job.returncode for job in jobs], [0, 0])
        self.assertEqual(len(paths), 1)
        self.assertEqual(len(Run.open(paths.pop()).frames), 5)
        self.assertEqual([p.name for p in self.sims.iterdir() if "partial" in p.name], [])

    def test_divergence_is_recorded_and_publishes_nothing(self) -> None:
        good = self.clip.window(2596, 2600).bake(self.settings, log=self.quiet)
        before = good.path.read_bytes()
        mesh = mesh_cloth().replace(solver=QUICK)
        failure = FloatingPointError("non-finite garment state at frame 2598; frame 2597 was the last valid one")
        with mock.patch.object(mesh_garment, "simulate_garment", side_effect=failure), self.assertRaises(FloatingPointError):
            self.clip.window(2596, 2600).bake(mesh, log=self.quiet)
        self.assertIsNone(self.clip.window(2596, 2600).find(mesh))
        self.assertEqual(good.path.read_bytes(), before)
        self.assertEqual(len(list(self.sims.glob("*.failed.json"))), 1)
        self.assertEqual(len(list(self.sims.glob("*.npz"))), 1)

    def test_simultaneous_comparisons_keep_their_own_runs(self) -> None:
        """The real launcher with a stand-in for Blender that records its request, and no Make builds."""
        window = self.clip.window(2596, 2600)
        runs = [window.bake(self.settings.replace(garment=self.settings.garment.replace(drag=drag)), log=self.quiet) for drag in (1.0, 2.0, 3.0, 4.0)]
        launched: list[Request] = []

        def blender(command: list[str], **_: object) -> None:
            launched.append(Request.from_json(Path(command[-1]).read_text(encoding="utf-8")))

        with (mock.patch.object(launch.subprocess, "run", side_effect=blender), mock.patch.object(launch, "install_mmd_tools"),
              ThreadPoolExecutor(2) as pool):
            list(pool.map(lambda pair: window.compare(*pair), ((runs[0], runs[1]), (runs[2], runs[3]))))
        self.assertEqual({r.runs for r in launched}, {(runs[0].path, runs[1].path), (runs[2].path, runs[3].path)})
        self.assertTrue(all(r.review == "2596-2600" for r in launched))

    def test_legacy_caches_open_but_say_so(self) -> None:
        run = self.clip.window(2596, 2600).bake(self.settings, log=self.quiet)
        arrays = npz.read(run.path)
        arrays.pop("provenance")
        legacy = self.sims / "old.npz"
        npz.write(legacy, arrays)
        opened = Run.open(legacy)
        self.assertFalse(opened.inputs_recorded)
        self.assertIsNone(opened.surface)


@have_recordings
class BakePath(unittest.TestCase):
    """The bake stores exactly what the simulation returned, and a failed write leaves nothing."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.sims = Path(folder.name) / "sims"

    def test_bake_stores_the_simulation(self) -> None:
        settings = files.resolve("m07-fitted", overrides=[*FAST, "skirt_shape=150"]).physics
        run = bake.bake(settings, RECORDING, SHORT, cache_dir=self.sims, log=lambda _: None)
        motion = load_rig_motion(RIG_RECORDING)
        direct = simulate_bones(flatten(settings), motion, SHORT, surface=CharacterSurface(SurfaceRecording.load(SURFACE_RECORDING)))
        guides = to_world(direct.x, torch.linalg.inv(motion.rig.world)).half()
        self.assertTrue(torch.equal(run.tensors("guides")["guides"], guides))

    def test_failed_write_keeps_earlier_runs(self) -> None:
        good = bake.bake(files.resolve("m07-fitted", overrides=FAST).physics, RECORDING, SHORT, cache_dir=self.sims, log=lambda _: None)
        before = good.path.read_bytes()
        with mock.patch.object(bake, "write_run", side_effect=OSError("disk full")), self.assertRaises(OSError):
            bake.bake(files.resolve("m07-fitted", overrides=[*FAST, "skirt_drag=3"]).physics, RECORDING, SHORT, cache_dir=self.sims,
                      log=lambda _: None)
        self.assertEqual(good.path.read_bytes(), before)
        self.assertEqual([p.name for p in self.sims.glob("*.npz")], [good.path.name])


if __name__ == "__main__":
    unittest.main()
