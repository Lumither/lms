"""The worker protocol between Blender and Luminous, with real workers and the prepared character instead of Blender."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from lms.preparation.addon_package import package
from lms.workspace.paths import REPOSITORY
from luminous.character_asset import CAMERA, CAMERA_HEIGHT, CAMERA_WIDTH
from luminous.config import DEFAULT
from luminous.scene import Scene
from tests.test_luminous import ASSET, have_asset

if TYPE_CHECKING:
    from studio.luminous_studio import bridge
else:  # the package itself needs Blender, this module does not
    sys.path.append(str(REPOSITORY / "studio" / "luminous_studio"))
    import bridge

RUNTIME = {"root": str(REPOSITORY), "python": sys.executable}


def character() -> list[tuple[int, bridge.Mesh]]:
    """The prepared character's meshes, as Blender would send them."""
    import torch

    assert ASSET is not None
    scene = Scene(ASSET, torch.device("cpu"))
    vertices, faces = scene.vertices.numpy(), scene.faces.numpy()
    out = []
    for part in np.unique(faces[:, 3]):
        used, index = np.unique(faces[faces[:, 3] == part, :3], return_inverse=True)
        out.append((int(part), (vertices[used].copy(), index.reshape(-1, 3).astype("<i4"))))
    return out


def job(width: int, height: int, **settings: float) -> bridge.Job:
    """The full view, rendered on the CPU."""
    matrix = np.eye(4)
    matrix[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # a Blender camera looking along +y
    matrix[:3, 3] = np.array([CAMERA[0] - 617, -CAMERA[2], 2220 - CAMERA[1]]) / bridge.UNITS
    half = np.array([CAMERA_WIDTH, CAMERA_HEIGHT]) / 2 / bridge.UNITS
    view: bridge.Job = bridge.camera_settings(matrix, np.stack((-half, half)), [0.01, 10.0], width, height)
    view.update(device="cpu", rays="embree", config=replace(DEFAULT, **settings).document())
    return view


class Camera(unittest.TestCase):
    def test_blender_and_luminous_agree_on_the_full_view(self) -> None:
        np.testing.assert_allclose(job(480, 720)["frame"], [1700.0, -154.0, -66.0], atol=1e-9)


@have_asset
class Worker(unittest.TestCase):
    def test_passes_add_up_to_the_picture(self) -> None:
        settings = job(120, 180, samples=8)
        with tempfile.TemporaryDirectory() as folder:
            bridge.write_scene(Path(folder), settings, character())
            combined = bridge.execute(Path(folder), RUNTIME)
            assert combined is not None
            direct, bounce = (bridge.read_pass(Path(folder), name, 120, 180)[:, :, :3] for name in bridge.PASSES)
        self.assertGreater(bounce.mean(), 0)
        raw = (direct + DEFAULT.bounce * bounce) * 2**DEFAULT.exposure
        gray = raw @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        saturated = np.maximum(gray[:, :, None] * (1 - DEFAULT.saturation) + DEFAULT.saturation * raw, 0)
        knee = DEFAULT.shoulder
        expected = np.minimum(saturated, knee) + (1 - knee) * (1 - np.exp(-np.maximum(saturated - knee, 0) / (1 - knee)))
        np.testing.assert_allclose(combined[:, :, :3], expected, atol=2e-6)

    def test_cancelling_stops_the_worker(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            bridge.write_scene(Path(folder), job(480, 720, samples=512), character())
            self.assertIsNone(bridge.execute(Path(folder), RUNTIME, cancelled=lambda: True))

    def test_a_failed_worker_says_why(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            bridge.write_scene(Path(folder), job(120, 180) | {"asset": "/nowhere.glb"}, character())
            with self.assertRaisesRegex(RuntimeError, "nowhere.glb"):
                bridge.execute(Path(folder), RUNTIME)


@have_asset
class Viewport(unittest.TestCase):
    """One persistent worker through a whole session: drag, relight, deform, change topology."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = bridge.Session(Path(folder.name), RUNTIME)
        self.addCleanup(self.session.close)

    def wait(self, *, motion: bool) -> tuple[bridge.Job, npt.NDArray[np.float32]]:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if result := self.session.receive():
                info, rgba = result
                if info["revision"] == self.session.revision and (info["motion"] if motion else info["done"]):
                    self.assertTrue(0 <= rgba.min() and rgba.max() <= 1.00001)
                    return info, rgba
            time.sleep(0.005)
        raise TimeoutError("The viewport worker did not answer")

    def test_session(self) -> None:
        view = job(96, 144, samples=8)
        view.update(motion_scale=0.5, threshold=0.025, temporal=True, svgf=True)
        meshes = character()
        self.session.submit(view, meshes)
        self.assertEqual(self.wait(motion=True)[0]["bvh"], "build")
        self.assertLess(self.wait(motion=False)[0]["mean"], 8)

        view["frame"][1] += 20
        self.session.submit(view)
        moved, _ = self.wait(motion=True)
        self.assertEqual(moved["bvh"], "reuse")
        self.assertGreater(moved["mean"], 1)

        view["config"] = replace(DEFAULT, samples=8, key_power=0.25).document()
        self.session.submit(view)
        self.assertEqual(self.wait(motion=True)[0]["mean"], 1)  # other light, so no history

        for _, (vertices, _) in meshes:
            vertices[:, 0] += 220
        self.session.submit(view, meshes)
        self.assertEqual(self.wait(motion=True)[0]["bvh"], "refit")
        view.update(threshold=0, temporal=False, svgf=False)
        self.session.submit(view)
        _, refitted = self.wait(motion=False)

        self.session.submit(view, meshes[:-1])
        self.assertEqual(self.wait(motion=True)[0]["bvh"], "build")
        self.session.submit(view, meshes)
        final, rebuilt = self.wait(motion=False)
        self.assertEqual((final["mean"], final["bvh"]), (8, "build"))
        np.testing.assert_allclose(refitted, rebuilt, atol=1e-5)


class Package(unittest.TestCase):
    def test_the_zip_holds_the_addon_and_nothing_else(self) -> None:
        with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(package(Path(folder) / "addon.zip")) as archive:
            self.assertEqual({Path(name).name for name in archive.namelist()},
                             {"__init__.py", "bridge.py", "viewport.py", "settings.py", "yyb.py", "runtime.json"})
            self.assertEqual({Path(name).parent.name for name in archive.namelist()}, {"luminous_studio"})


if __name__ == "__main__":
    unittest.main()
