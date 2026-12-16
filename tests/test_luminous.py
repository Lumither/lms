"""The renderer: settings, sampling, ray backends and the character asset it reads."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from PIL import Image

from lms import assets
from lms.assets import YYB10th
from lms.preparation import materials
from luminous import yyb
from luminous.backend import select
from luminous.config import DEFAULT, PRESETS, Settings
from luminous.live import progressive, reproject
from luminous.metal import Metal
from luminous.pmx import read_pmx
from luminous.renderer import Film, denoise, display, lighting, render, tone_map
from luminous.scene import Scene
from luminous.shading import Studio
from luminous.tracing import Embree


class SettingsTest(unittest.TestCase):
    def test_preset_roundtrip(self) -> None:
        for preset in PRESETS.values():
            self.assertEqual(
                Settings.parse(json.loads(json.dumps(preset.document()))), preset
            )
        for field, value in (
            ("samples", True),
            ("mistyped", 1),
            ("zoom", 0),
            ("rim_direction", [0, 0, 0]),
            ("hair_tint", [1, 1]),
            ("exposure", float("nan")),
            ("seed", 1.5),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                Settings.parse({"version": 1, "settings": {field: value}})

    def test_framing(self) -> None:
        film = Film(400, 600, 1000, 50, 0, 4000)
        crop = film.framed(replace(DEFAULT, zoom=2.0, shift_x=0.1, shift_y=0.2))
        self.assertEqual((crop.span, crop.left, crop.top), (500.0, 400.0, 75.0))


def _asset() -> Path | None:
    try:
        return materials.prepare(log=lambda line: None)
    except (OSError, ValueError):
        return None


ASSET = _asset()
have_asset = unittest.skipIf(ASSET is None, "the character's model or textures are not here")


@have_asset
class RenderTest(unittest.TestCase):
    studio: Studio

    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(2)
        assert ASSET is not None
        scene = Scene(ASSET, torch.device("cpu"))
        cls.studio = Studio(scene, Embree(scene, threads=2))

    def test_wavefront_matches_tiles(self) -> None:
        film = Film.preset(self.studio.scene, "bust", 48)
        fixed = Studio(self.studio.scene, self.studio.query, wavefront=True)
        result = render(fixed, film, 9, 4096, 42)
        expected = render(self.studio, film, 9, 4096, 42)
        for name in ("direct", "indirect", "ao", "coverage", "depth"):
            torch.testing.assert_close(
                getattr(result, name), getattr(expected, name), atol=2e-5, rtol=2e-5
            )

    def test_live_history_and_convergence(self) -> None:
        film = Film.preset(self.studio.scene, "bust", 48)
        stream = progressive(self.studio, film, 9, 42, 0, lambda: False)
        _, first, _ = next(stream)
        again = reproject(first, first)
        self.assertGreater(again.count.max().item(), 1)
        unrelated = replace(first, film=replace(film, left=film.left + film.span * 2))
        reset = reproject(first, unrelated)
        torch.testing.assert_close(reset.count, first.count)
        stop, frame, done = list(stream)[-1]
        self.assertTrue(done)
        self.assertEqual(stop, 9)
        reference = render(self.studio, film, 9, 4096, 42)
        for name in ("direct", "indirect", "coverage", "depth"):
            torch.testing.assert_close(
                getattr(frame.layers, name),
                getattr(reference, name),
                atol=2e-5,
                rtol=2e-5,
            )
        self.assertFalse(list(progressive(self.studio, film, 9, 42, 0, lambda: True)))

    def test_backend_selection(self) -> None:
        with self.assertRaises(ValueError):
            select(self.studio.scene, 2, "metal")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires an MPS device")
    def test_metal_matches_embree(self) -> None:
        # Controlled translucent layers give unambiguous barycentrics, fringe,
        # transmittance, miss, and near/far clipping checks.
        meshes = []
        for part, z in ((21, 3), (19, 2), (1, 1)):
            v = np.array(
                [[x, y, z, 0, 0, 1, 0, 0] for x, y in ((0, 0), (2, 0), (0, 2))],
                dtype=np.float32,
            )
            meshes.append((part, v, np.array([[0, 1, 2]], dtype=np.int32)))
        assert ASSET is not None
        scene = Scene(ASSET, torch.device("mps"), geometry=meshes)
        _, _, layouts, atlas = scene.cpu_buffers()
        atlas[int(layouts[19, 0]), 3] = 128
        atlas[int(layouts[1, 0]), 3] = 255
        scene.atlas = atlas.to("mps")
        cpu = Embree(scene, 2)
        gpu = Metal(scene)
        p = torch.tensor(
            [[0.2, 0.3, 4.0], [0.3, 0.2, 4.0], [5.0, 5.0, 4.0]], device="mps"
        )
        d = torch.tensor([[0.0, 0.0, -1.0]], device="mps").expand_as(p)
        u = torch.tensor([[0.1], [0.9], [0.5]], device="mps")
        for kind in (0, 1, 2):
            for far in (1.5, 2.5, 10.0):
                ids, hits = cpu(p, d, u, kind, far)
                other, values = gpu(p, d, u, kind, far)
                torch.testing.assert_close(other, ids)
                torch.testing.assert_close(values, hits, atol=1e-5, rtol=1e-5)

        for _, vertices, _ in meshes:
            vertices[:, 0] += 4
        self.assertTrue(scene.update_geometry(meshes))
        gpu.refit()
        cpu.refit()
        other, _ = gpu(p, d, u)
        self.assertTrue((other == -1).all().item())
        moved = p + p.new_tensor([4, 0, 0])
        expected, _ = cpu(moved, d, u)
        actual, _ = gpu(moved, d, u)
        torch.testing.assert_close(actual, expected)
        self.assertGreaterEqual(actual[0].item(), 0)

    def test_visibility(self) -> None:
        p = torch.tensor([[700.0, 260.0, 4000.0], [-5000.0, 260.0, 4000.0]])
        d = torch.tensor([[0.0, 0.0, -1.0]]).expand_as(p)
        u = torch.full((2, 1), 0.5)
        ids, hits = self.studio.query(p, d, u)
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(hits.shape, (2, 4))
        self.assertGreaterEqual(ids[0].item(), 0)
        self.assertEqual(ids[1].item(), -1)
        _, shadows = self.studio.query(p, d, u, kind=2)
        self.assertLess(shadows[0, 2].item(), 0.01)
        self.assertEqual(shadows[1, 2].item(), 1.0)

    def test_sampling_and_light(self) -> None:
        film = Film.preset(self.studio.scene, "bust", 32)
        layers = render(self.studio, film, 4, 4096, 42)
        tiled = render(self.studio, film, 4, 512, 42)
        torch.testing.assert_close(tiled.direct, layers.direct, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            tiled.indirect, layers.indirect, atol=1e-5, rtol=1e-5
        )
        direct, bounce = denoise(layers, film.span / film.width)
        self.assertGreater(bounce.mean().item(), 0.0)
        unfiltered = replace(
            DEFAULT, denoise_direct=0.0, denoise_bounce=0.0, bloom_power=0.0
        )
        raw, gi = lighting(layers, film.span / film.width, unfiltered)
        torch.testing.assert_close(raw, layers.direct)
        torch.testing.assert_close(gi, layers.indirect)
        gray = tone_map(direct, replace(DEFAULT, saturation=0.0))
        torch.testing.assert_close(gray[..., 0], gray[..., 2])
        beauty = display(direct + bounce)
        self.assertTrue(torch.isfinite(beauty).all())
        self.assertTrue((beauty >= display(direct)).all())


@have_asset
class CharacterAsset(unittest.TestCase):
    def test_materials_are_bound_by_name(self) -> None:
        model = read_pmx(YYB10th.path)
        self.assertEqual(tuple(m.name for m in model.materials), yyb.NAMES)
        self.assertEqual(yyb.parts(["Hair01", "body01"]), [19, 0])
        self.assertIsNone(yyb.parts(["Hair01", "another model"]))

    def test_textures_survive_unchanged(self) -> None:
        assert ASSET is not None
        character = YYB10th.path
        model, scene = read_pmx(character), Scene(ASSET, torch.device("cpu"))
        for part in (0, 19, 30):
            offset, width, height = (int(v) for v in scene.layouts[part])
            stored = scene.atlas[offset : offset + width * height].reshape(height, width, 4).numpy()
            file = character.parent / model.textures[model.materials[part].texture]
            np.testing.assert_array_equal(stored, np.asarray(Image.open(file).convert("RGBA")))

    def test_eyes_follow_the_iris(self) -> None:
        assert ASSET is not None
        scene = Scene(ASSET, torch.device("cpu"))
        still = scene.eyes.clone()
        iris = scene._iris.copy()
        iris[:, 0] += 50
        scene.anchor_eyes([(yyb.IRIS, iris, np.array([[0, 1, 2]]))])
        self.assertTrue(scene.eyes_tracked)
        torch.testing.assert_close(scene.eyes - still, torch.tensor([[50.0, 0.0], [50.0, 0.0]]), atol=1e-3, rtol=0)
        scene.anchor_eyes([(yyb.IRIS, iris[:-1], np.array([[0, 1, 2]]))])
        self.assertFalse(scene.eyes_tracked)
        torch.testing.assert_close(scene.eyes, still)

    def test_a_texture_names_a_new_asset_and_a_motion_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            source = YYB10th
            copy = Path(folder) / "assets" / source.file
            names = {t for t in read_pmx(source.path).textures if (source.path.parent / t).suffix == ".png"}
            for name in (copy.name, *names):
                (copy.parent / name).parent.mkdir(parents=True, exist_ok=True)
                (copy.parent / name).write_bytes((source.path.parent / name).read_bytes())
            with mock.patch.object(assets, "ASSETS", Path(folder) / "assets"), mock.patch.object(materials, "CACHE", Path(folder) / "cache"):
                first = materials.prepare(log=lambda line: None)
                self.assertEqual(materials.status(source), "ok")
                (Path(folder) / "assets" / "new dance.vmd").write_bytes(b"motion")
                self.assertEqual(materials.prepare(log=lambda line: None), first)
                texture = copy.parent / "tex" / "q.png"
                Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(texture)
                with self.assertRaisesRegex(FileNotFoundError, "prepare-character"):
                    materials.require()
                self.assertNotEqual(materials.prepare(log=lambda line: None), first)
                self.assertTrue(first.exists())
                texture.unlink()
                with self.assertRaisesRegex(FileNotFoundError, "q.png"):
                    materials.prepare(log=lambda line: None)


class Pmx(unittest.TestCase):
    def test_other_files_are_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.pmx"
            for data in (b"", b"PMX ", b"GLTF" + bytes(64), b"PMX \x00\x00\x00\x40\x08" + bytes(20)):
                path.write_bytes(data)
                with self.subTest(data), self.assertRaises(ValueError):
                    read_pmx(path)


if __name__ == "__main__":
    unittest.main()
