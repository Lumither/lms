"""Requests, shots and notes as data; the launcher without Blender; and strain on shapes whose answer is known."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch

from lms import Clip, Frames
from lms import __main__ as command_line
from lms.assets import Motion, PatchworkStaccato, Pivots, YYB10th, YYBBone
from lms.evaluation import Evaluation, launch, review
from lms.evaluation.request import Overlay, Renderer, Request
from lms.evaluation.shots import CLOSE_HEIGHT, Bookmark, Camera, Notes, View, read_notes, write_notes
from lms.metrics.frame_inspection import edge_strain
from lms.physics import files
from lms.workspace.paths import REPOSITORY
from tests.recordings import have_recordings

SPIN = Motion(id="spin", name="回る", file="踊り/spin.vmd", pivots=Pivots.ALIGNED, windows={"turn": Frames(3, 9)})  # described nowhere else
QUICK = ("solver.settle=2", "solver.compensate=0", "solver.substeps=4", "solver.iterations=3")


class Data(unittest.TestCase):
    def test_a_request_survives_the_trip(self) -> None:
        request = Request(Path("/a b/ミク.blend"), "run", YYB10th, SPIN, "4650-4850", (Path("a.npz"), Path("b.npz")), Renderer.SOLID, True, 4817,
                          Camera.track(YYBBone.LEFT_THIGH, View.LEFT, 0.9, (0.1, 0, -0.2)), (Bookmark(4744, "髪", Camera()), Bookmark(4817, "thigh")), (Overlay.STRAIN,))
        self.assertEqual(Request.from_json(request.to_json()), request)

    def test_impossible_requests_are_refused(self) -> None:
        changes: list[dict[str, Any]] = [dict(source="run"), dict(source="motion", runs=(Path("a"),)),                                          dict(source="motion", overlays=(Overlay.STRAIN,)), dict(source="film")]
        for change in changes:
            with self.subTest(change), self.assertRaises(ValueError):
                Request(scene=Path("s.blend"), character=YYB10th, motion=SPIN, **change)

    def test_bad_shots_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            Camera(height=0)

    def test_notes_keep_their_order_and_damage_is_not_overwritten(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sub" / "motion.json"
            self.assertEqual(read_notes(path), Notes())
            write_notes(path, Notes((Bookmark(9, "late"), Bookmark(3, "early", Camera.track("頭"))), Camera()))
            self.assertEqual([b.frame for b in read_notes(path).bookmarks], [3, 9])
            path.write_text('{"bookmarks": [{"frame": 3}]}')
            with self.assertRaisesRegex(ValueError, "damaged"):
                read_notes(path)


class Strain(unittest.TestCase):
    rest = torch.tensor([[0.0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 1, 0]], dtype=torch.float64)
    edges = torch.tensor([[0, 1], [0, 2], [1, 2]])

    def test_known_lengths(self) -> None:
        now = self.rest.clone()
        now[1, 0], now[2, 1] = 2.2, 0.75
        self.assertTrue(torch.allclose(edge_strain(now, self.rest, self.edges)[:2], torch.tensor([0.1, -0.25], dtype=torch.float64)))

    def test_rigid_motion_strains_nothing(self) -> None:
        turn = torch.linalg.matrix_exp(torch.tensor([[0.0, -1.3, 0.4], [1.3, 0, -0.2], [-0.4, 0.2, 0]], dtype=torch.float64))
        moved = self.rest @ turn.T + torch.tensor([5.0, -3, 1])
        self.assertLess(float(edge_strain(moved, self.rest, self.edges).abs().max()), 1e-12)

    def test_an_edge_without_length_has_no_strain(self) -> None:
        strain = edge_strain(self.rest + torch.rand(4, 3), self.rest, torch.tensor([[2, 3], [0, 1]]))
        self.assertEqual(strain.isnan().tolist(), [True, False])


@have_recordings
class Launching(unittest.TestCase):
    """Real runs, with the builds and Blender replaced by a record of what would start."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        from lms import clip

        self.requests: list[Request] = []
        self.options: list[dict] = []
        patches = (mock.patch.object(clip, "SIMULATIONS", Path(folder.name) / "simulations"),
                   mock.patch.object(review, "open_request", self.record), mock.patch.object(launch, "open_request", self.record),
                   mock.patch.object(launch.blender_process, "command", side_effect=AssertionError("a unit test would open Blender")),
                   mock.patch("lms.preparation.clips.prepare_clip"),
                   mock.patch("lms.preparation.clips.player"))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def record(self, request: Request, **options: object) -> None:
        self.requests.append(request)
        self.options.append(options)

    def test_command_line_and_python_ask_for_the_same(self) -> None:
        arguments = ["lms", "compare", "bone-lattice", "soft", "--frames", "2596-2600", "--warmup", "2", "--renderer", "solid", "--at", "2598",
                     "--track", "左足", "--view", "left", *(a for change in QUICK for a in ("--set", change))]
        with mock.patch.object(sys, "argv", arguments):
            self.assertEqual(command_line.main(), 0)
        window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(2596, 2600, warmup=2)
        review = Evaluation(window)
        review.compare(*(window.bake(files.resolve(p, overrides=QUICK).physics, log=lambda line: None) for p in ("bone-lattice", "soft")))
        review.camera = Camera.track(YYBBone.LEFT_THIGH, View.LEFT)
        review.open(frame=2598, renderer=Renderer.SOLID)
        self.assertEqual(self.requests[0], self.requests[1])

    def test_frames_a_run_lacks_are_refused(self) -> None:
        clip = Clip.open(character=YYB10th, motion=PatchworkStaccato)
        run = clip.window(2596, 2600).bake(files.resolve("bone-lattice", overrides=QUICK).physics, log=lambda line: None)
        with self.assertRaisesRegex(ValueError, "not 2590-2600"):
            Evaluation(clip.window(2590, 2600)).show(run)
        review = Evaluation(clip.window(2596, 2600))
        with self.assertRaisesRegex(ValueError, "show or compare"):
            review.open()
        review.show(run)
        with self.assertRaisesRegex(ValueError, "not simulated"):
            review.open(frame=2601)
        with self.assertRaises(ValueError):
            review.bookmark(7450, "after the end")
        self.assertEqual(self.requests, [])


class Programs(unittest.TestCase):
    def test_solid_builds_nothing(self) -> None:
        """What open_request starts and needs, with the processes themselves replaced."""
        for renderer, needs in ((Renderer.SOLID, 0), (Renderer.LUMINOUS, 1)):
            with (mock.patch.object(launch, "install_mmd_tools"), mock.patch.object(launch.subprocess, "run") as run,
                  mock.patch.object(launch.native_libraries, "require") as library, mock.patch.object(launch.materials, "prepare") as materials,
                  mock.patch.object(launch.blender_process, "command", return_value=["blender"]), self.subTest(renderer)):
                launch.open_request(Request(Path(__file__), "motion", YYB10th, SPIN, renderer=renderer))
                self.assertEqual((library.call_count, materials.call_count), (needs, needs))
                self.assertEqual([c.args[0] for c in run.call_args_list], [["blender"]])

    def test_conflicting_arguments_are_refused_before_any_work(self) -> None:
        conflicts = ("--preset soft --pivots stock", "--set skirt.drag=3", "--overlays strain", "--warmup 5", "--frames 9-3", "--frames spin",
                     "--physics bullet --overlays strain", "--preset nothing", "--preset soft --set skirt.dragg=3", "--clip yyb-10th/nothing",
                     "--clip yyb-10th")
        for text in conflicts:
            with (self.subTest(text), mock.patch.object(sys, "argv", ["lms", "eval", *text.split()]), mock.patch.object(subprocess, "run") as run,
                  mock.patch.object(subprocess, "Popen") as popen):
                self.assertEqual(command_line.main(), 2)
                self.assertEqual((run.call_count, popen.call_count), (0, 0))
        with self.assertRaises(SystemExit):
            command_line.parse(["eval", "--preset", "soft", "--physics", "bullet"])

    def test_the_command_line_offers_what_requests_accept(self) -> None:
        """Its choices are written out, because importing them would fix the paths before the options are read."""
        done = subprocess.run((sys.executable, "-B", "-m", "lms", "eval", "--help"), cwd=REPOSITORY, capture_output=True, text=True).stdout
        for choices in (Renderer, Overlay, View):
            self.assertIn("{" + ",".join(choices) + "}", done)
        self.assertEqual(command_line.parse(["eval"]).height, CLOSE_HEIGHT)


if __name__ == "__main__":
    unittest.main()
