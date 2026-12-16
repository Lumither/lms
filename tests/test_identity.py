"""What names a simulation, and what must not."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lms.blender.ui.property_values import from_ui, to_ui
from lms.configuration import ConfigError
from lms.engine import identity
from lms.frames import Frames
from lms.motion.recording import Recording
from lms.physics import files
from lms.physics.contact import body_fields
from lms.physics.presets import mesh_cloth
from lms.workspace.digests import file_digest
from tests.recordings import RECORDING, RIG_RECORDING, have_grid, have_recordings


@have_recordings
class Identity(unittest.TestCase):
    """What names a simulation: settings, frames, recordings, code and field data."""

    def ident(self, *overrides: str, preset: str = "m07-fitted", frames: Frames = Frames(2516, 2560),
              recording: Recording = RECORDING) -> identity.Identity:
        return identity.simulation_identity(files.resolve(preset, overrides=overrides).physics, frames, recording)

    def test_equivalent_configs_share_identity(self) -> None:
        self.assertEqual(self.ident("skirt_shape=80", "panel_drag=2"), self.ident("panel_drag=2.0", "skirt.shape=80.000"))
        self.assertEqual(self.ident(), self.ident("skirt_shape=400"))

    def test_python_files_command_line_and_blender_agree(self) -> None:
        """One simulation described in four ways is one run."""
        base = mesh_cloth()
        python = base.replace(garment=base.garment.replace(substeps=64), hair=None)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "mine.toml"
            file.write_text(files.to_toml(python, "test"), encoding="utf-8")
            from_file = files.load(file)
        panel = from_ui(to_ui(python))
        flags = files.resolve("mesh-cloth", overrides=["garment.substeps=64", "hair.enabled=off"]).physics
        keys = {identity.simulation_identity(p, Frames(2516, 2560), RECORDING).key for p in (python, from_file, panel, flags)}
        self.assertEqual(len(keys), 1)

    def test_changes_invalidate(self) -> None:
        base = self.ident().key
        self.assertNotEqual(base, self.ident("skirt_shape=80").key)
        self.assertNotEqual(base, self.ident("contact_fit=50").key)
        self.assertNotEqual(base, self.ident(frames=Frames(2517, 2560)).key)

    def test_record_names_only_what_changes_the_result(self) -> None:
        self.assertEqual(set(self.ident().record), {"schema", "params", "frames", "inputs", "surface", "binding", "code", "arithmetic"})

    @have_grid
    def test_code_is_the_selected_models_code(self) -> None:
        lattice, mesh, grid = (set(self.ident(preset=p).record["code"]) for p in ("m07-fitted", "m08-mesh", "m08-grid"))
        self.assertFalse(lattice & {"csrc/garment.cpp", "lms/physics/cloth/mesh_garment.py"})
        self.assertLessEqual({"csrc/garment.cpp", "lms/physics/cloth/mesh_garment.py", "lms/physics/contact/body_queries.py", "garment.dylib"}, mesh)
        self.assertEqual(grid - mesh, set(identity.FIELD_SOURCES))
        self.assertFalse([f for f in lattice | grid if "metrics" in f or "playback" in f or "blender" in f])

    def test_changed_code_invalidates(self) -> None:
        base = self.ident().key
        with tempfile.TemporaryDirectory() as d:
            for name in (*identity.BAKE_SOURCES, *identity.BONE_SOURCES):
                (Path(d) / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(identity.REPOSITORY / name, Path(d) / name)
            library = Path(d) / identity.BONE_LIBRARY.name
            shutil.copyfile(identity.BONE_LIBRARY, library)
            with mock.patch.multiple(identity, REPOSITORY=Path(d), BONE_LIBRARY=library):
                self.assertEqual(self.ident().key, base)
                for changed in (Path(d) / "csrc/bones.cpp", library):
                    with self.subTest(changed.name):
                        before = self.ident().key
                        changed.write_bytes(changed.read_bytes() + b" ")
                        self.assertNotEqual(self.ident().key, before)

    @unittest.skipUnless(body_fields.NETWORK.exists(), "trained field missing (uv run python -m experiments.fit_body_fields neural-train)")
    def test_changed_weights_invalidate_only_the_neural_run(self) -> None:
        neural, grid = self.ident(preset="m08-neural"), self.ident(preset="m08-grid")
        with tempfile.TemporaryDirectory() as d:
            weights = Path(d) / body_fields.NETWORK.name
            weights.write_bytes(body_fields.NETWORK.read_bytes() + b"\0")
            with mock.patch.object(body_fields, "NETWORK", weights):
                self.assertNotEqual(self.ident(preset="m08-neural").key, neural.key)
                self.assertEqual(self.ident(preset="m08-grid").key, grid.key)

    def test_input_identity_is_content(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "copy.npz"
            shutil.copyfile(RIG_RECORDING, copy)
            self.assertEqual(file_digest(copy), file_digest(RIG_RECORDING))
            data = bytearray(copy.read_bytes())
            data[-100] ^= 1
            copy.write_bytes(bytes(data))
            self.assertNotEqual(file_digest(copy), file_digest(RIG_RECORDING))

    def test_surface_is_named_exactly_when_it_is_read(self) -> None:
        without = Recording(RIG_RECORDING, None)
        self.assertIsNone(self.ident(preset="m05-bundle", recording=without).record["surface"])
        self.assertIsNotNone(self.ident("contact=pmx", preset="m08-mesh").record["surface"])  # the garment reads it
        with self.assertRaises(ConfigError):
            self.ident(recording=without)

    def test_garment_variants_share_rest_compensation(self) -> None:
        key = lambda *o: identity.compensation_key(files.resolve("m08-mesh", overrides=o).physics, RIG_RECORDING)  # noqa: E731
        self.assertEqual(key(), key("garment_contact=grid", "garment_substeps=8"))
        self.assertNotEqual(key(), key("gravity=9"))
        self.assertNotEqual(key(), key("cloth_model=lattice"))
