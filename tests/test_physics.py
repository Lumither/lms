"""Physics as values: construction, derivation, files, and what old names and runs still mean."""

from __future__ import annotations

import ctypes
import json
import pickle
import subprocess
import sys
import tempfile
import tomllib
import unittest
from dataclasses import FrozenInstanceError, fields
from pathlib import Path
from typing import Any

from lms.blender.ui.property_values import from_ui, to_ui
from lms.configuration import ConfigError
from lms.interop import npz
from lms.physics import ContinueFrom, Physics, PlaceOnFirstPose, RampFromBindPose, Solver, files
from lms.physics.cloth import LatticeSkirt, MeshGarment, Panels
from lms.physics.composition import SCHEMA
from lms.physics.contact import Capsules, FittedCapsules, GridSDF, NeuralSDF, PmxCapsules, SkinnedMesh
from lms.physics.hair import RodHair, ShapeHair, TreeHair
from lms.physics.parameters import Params, flatten, from_stored
from lms.physics.presets import BUILT_IN, bone_lattice, mesh_cloth, mesh_cloth_against
from lms.physics.tie import ClothTie, RodTie
from lms.workspace.paths import GENERATED, REPOSITORY

M07_RUN = GENERATED / "M07-Contact" / "full-fitted-0bbd5e3d.npz"
M05_RUN = GENERATED / "M05-Full" / "full-bundle.npz"
ARCHIVED = REPOSITORY / ".reference" / "configs" / "physics"  # the files the built-in presets replaced


class Values(unittest.TestCase):
    def test_a_whole_configuration_can_be_written_down(self) -> None:
        physics = Physics(garment=MeshGarment(body_contact=GridSDF(), substeps=32), tie=RodTie(rows=9), hair=None,
                          contact=FittedCapsules(percentile=75), solver=Solver(start=PlaceOnFirstPose(), compensation=0))
        params = flatten(physics)
        self.assertEqual((params.cloth_model, params.garment_contact, params.garment_substeps), ("mesh", "grid", 32))
        self.assertEqual((params.tie_model, params.tie_rows, params.hair, params.contact, params.init), ("rod", 9, False, "fitted", "place"))

    def test_values_cannot_change(self) -> None:
        base = mesh_cloth()
        with self.assertRaises(FrozenInstanceError):
            base.garment.substeps = 3  # type: ignore[misc]
        derived = base.replace(garment=base.garment.replace(substeps=3))
        self.assertEqual((base.garment.substeps, derived.garment.substeps), (192, 3))
        self.assertEqual(base, mesh_cloth())
        self.assertEqual(hash(base), hash(mesh_cloth()))
        self.assertEqual(pickle.loads(pickle.dumps(base)), base)  # for process pools; files never hold pickles

    def test_bad_values_are_named(self) -> None:
        bad: tuple[tuple[type[Any], dict[str, Any], str], ...] = (  # as a file or a careless caller might give them
            (LatticeSkirt, dict(drag=-1), "skirt.drag"), (MeshGarment, dict(substeps=0), "garment.substeps"), (TreeHair, dict(tail="curly"), "hair.tail"),
            (Solver, dict(gravity=float("nan")), "solver.gravity"), (MeshGarment, dict(body_contact=PmxCapsules()), "garment.body_contact"),
            (Physics, dict(tie=LatticeSkirt()), "tie"), (Physics, dict(contact=None), "contact.method"), (Physics, dict(solver=None), "Physics.solver"),
            (MeshGarment, dict(skirt_levels=1.5), "garment.skirt_levels"))
        for cls, values, name in bad:
            with self.subTest(name), self.assertRaisesRegex(ConfigError, name):
                cls(**values)
        with self.assertRaises(TypeError):
            LatticeSkirt(dragg=1)  # type: ignore[call-arg]
        with self.assertRaises(TypeError):
            mesh_cloth().garment.replace(substep=1)  # type: ignore[call-arg]

    def test_parts_that_cannot_work_together(self) -> None:
        with self.assertRaisesRegex(ConfigError, "RodTie"):
            Physics(hair=RodHair(), tie=RodTie())
        with self.assertRaisesRegex(ConfigError, "FittedCapsules"):
            Physics(garment=MeshGarment(body_contact=Capsules()), contact=PmxCapsules())

    def test_whole_numbers_become_decimals(self) -> None:
        self.assertEqual(LatticeSkirt(drag=2), LatticeSkirt(drag=2.0))
        self.assertIs(type(LatticeSkirt(drag=2).drag), float)

    def test_switching_a_part_off(self) -> None:
        bald = bone_lattice().replace(hair=None)
        self.assertFalse(flatten(bald).hair)
        unmasked = FittedCapsules(percentile=75, sleeves=True, masks_cloth=True)  # masks_hair is read by hair alone
        self.assertEqual(SCHEMA.to_record(bald), SCHEMA.to_record(bald.replace(contact=unmasked)))
        flat = bone_lattice().garment.replace(panels=None)
        self.assertFalse(flatten(Physics(garment=flat)).panels)
        self.assertFalse(flatten(Physics(garment=None)).cloth)

    def test_no_contact_is_not_the_exact_surface(self) -> None:
        base = mesh_cloth()
        free = base.replace(garment=base.garment.replace(body_contact=None))
        self.assertEqual((flatten(free).garment_contact, flatten(base).garment_contact), ("none", "mesh"))
        self.assertEqual(free.differences(base), ["garment.body_contact: 'mesh' -> 'none'"])

    def test_differences_name_the_decision_not_its_consequences(self) -> None:
        self.assertEqual(bone_lattice().replace(hair=None).differences(bone_lattice()), ["hair.enabled: True -> False"])
        self.assertEqual(Physics(garment=MeshGarment(substeps=192)).differences(Physics()),
                         ["garment.model: 'lattice' -> 'mesh'", "garment.substeps: unused -> 192"])
        for a in BUILT_IN.values():
            for b in BUILT_IN.values():
                self.assertEqual(bool(a().differences(b())), SCHEMA.to_record(a()) != SCHEMA.to_record(b()))

    def test_each_contact_variant_changes_one_thing(self) -> None:
        for contact, name in ((Capsules(), "capsules"), (GridSDF(), "grid"), (NeuralSDF(), "neural")):
            self.assertEqual(mesh_cloth_against(contact).differences(mesh_cloth()), [f"garment.body_contact: 'mesh' -> {name!r}"])
        self.assertEqual(mesh_cloth().garment.body_contact, SkinnedMesh())


class OneSchema(unittest.TestCase):
    def test_every_solver_value_is_described_once(self) -> None:
        self.assertEqual([f.name for f in fields(Params)], list(Params.__annotations__))
        self.assertEqual({f.name for f in SCHEMA.fields}, set(Params.__annotations__))
        self.assertEqual(len({f.key for f in SCHEMA.fields}), len(SCHEMA.fields))
        self.assertTrue(all(type(f.default) is f.about.kind for f in SCHEMA.fields))

    def test_unread_values_never_reach_the_solver(self) -> None:
        physics = SCHEMA.from_record(SCHEMA.to_record(bone_lattice()) | {"garment_substeps": 7, "hair_mass": 0.5, "tie_mass": 0.5, "surface_inner": False})
        self.assertEqual(physics, bone_lattice())
        self.assertFalse({"garment_substeps", "hair_mass"} & SCHEMA.read(physics))

    def test_every_alternative_survives_the_flat_form(self) -> None:
        hair = (None, TreeHair(contact_compliance=0.1, compliant_reach=0.4), RodHair(bend=1), ShapeHair(window=7))
        starts = (PlaceOnFirstPose(), RampFromBindPose(frames=9), ContinueFrom(preset="soft"))
        garments = (None, LatticeSkirt(panels=None), LatticeSkirt(panels=Panels(gap=0.01)), MeshGarment(body_contact=None, cloth_contact="all"))
        for strands in hair:
            for garment in garments:
                for start in starts:
                    physics = Physics(hair=strands, garment=garment, tie=ClothTie(mass=0.01), solver=Solver(start=start))
                    self.assertEqual(SCHEMA.from_record(SCHEMA.to_record(physics)), physics)
                    self.assertEqual(from_ui({k: ctypes.c_float(v).value if isinstance(v, float) else v for k, v in to_ui(physics).items()}), physics)


class Presets(unittest.TestCase):
    @unittest.skipUnless(ARCHIVED.is_dir(), "the archive is not here")
    def test_built_in_presets_equal_the_files_they_replaced(self) -> None:
        for path in ARCHIVED.glob("*.toml"):
            with self.subTest(path.stem):
                self.assertEqual(files.resolve(path).physics, BUILT_IN[path.stem]())

    @unittest.skipUnless(M07_RUN.exists(), "M07 reference run missing")
    def test_the_lattice_is_the_m07_reference(self) -> None:
        self.assertEqual(from_stored(json.loads(npz.read(M07_RUN, "params")["params"])), bone_lattice())

    def test_historical_runs_load(self) -> None:
        for run in (M05_RUN, M07_RUN):
            if run.exists():
                from_stored(json.loads(npz.read(run, "params")["params"]))

    def test_old_names_mean_the_same(self) -> None:
        self.assertEqual(files.load("m07-fitted"), bone_lattice())
        self.assertEqual(files.load("m08-mesh"), mesh_cloth())


class Files(unittest.TestCase):
    def test_old_command_lines_equal_the_preset(self) -> None:
        old = ("hair=true hair_model=tree compensate=12 hair_tail=straight hair_pmx_masks=1 cloth_pmx_masks=1 hair_drag=5 "
               "hair_volume_stride=1 tie_model=rod tie_rows=9 contact=fitted contact_fit=75 contact_sleeves=1 "
               "hair_contact_compliance=1e-3 hair_compliance_reach=0.6 hair_radius_scale=1.3").split()
        self.assertEqual(files.resolve(None, overrides=["init=place", *old]).physics, bone_lattice())

    def test_exports_read_back_the_same(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x.toml"
            for name, preset in BUILT_IN.items():
                path.write_text(files.to_toml(preset(), "test"), encoding="utf-8")
                self.assertEqual(files.resolve(path).physics, preset(), name)
                self.assertNotIn("garment.substeps" if name == "soft" else "hair.shape", str(tomllib.loads(path.read_text())))

    def test_the_last_layer_wins_and_is_named(self) -> None:
        found = files.resolve("soft", character={"skirt.drag": 3.0, "tie.drag": 3.0}, overrides=["skirt.drag=4", "cloth_radius=0.02"])
        params = flatten(found.physics)
        self.assertEqual((params.skirt_drag, params.tie_drag, params.skirt_radius, params.panel_radius), (4.0, 3.0, 0.02, 0.02))
        self.assertEqual([found.sources[n] for n in ("skirt_drag", "tie_drag", "skirt_mass")], ["command line", "character", "preset soft"])

    def test_strict_values(self) -> None:
        for bad in ("hair=maybe", "substeps=1.5", "substeps=0", "skirt_mass=-1", "contact=capsules", "gravity=abc", "friction=nan", "skirt_shape",
                    "frame_rate=24"):
            with self.subTest(bad), self.assertRaises(ConfigError):
                files.resolve(None, overrides=[bad])
        for good, want in (("hair=yes", True), ("hair=0", False), ("hair=OFF", False)):
            self.assertEqual(flatten(files.resolve(None, overrides=[good]).physics).hair, want)

    def test_unknown_names_suggest(self) -> None:
        with self.assertRaisesRegex(ConfigError, "skirt_shape"):
            files.resolve(None, overrides=["skirt_shap=10"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bad.toml"
            for text in ("[skirt]\nstiffness = 3\n", "[hair]\nmodel = 'os.system'\n", "[hair]\nmodel = {module = 'os'}\n", "not toml"):
                path.write_text(text)
                with self.subTest(text), self.assertRaisesRegex(ConfigError, "bad.toml|not one of"):
                    files.resolve(path)

    def test_changes_nothing_reads_are_reported(self) -> None:
        self.assertEqual(files.resolve("m07-fitted", overrides=["hair_shape_root=5"]).unread, ("hair.shape.rate_root",))
        self.assertFalse(files.resolve("m07-fitted").warnings())


class Lightness(unittest.TestCase):
    def test_definitions_load_nothing_heavy(self) -> None:
        script = ("import sys, lms.physics.presets, lms.assets, lms.physics.files, lms.evaluation.shots; lms.physics.presets.mesh_cloth()\n"
                  "print([m for m in ('torch', 'bpy', 'lms.physics.native', 'lms.physics.guides') if m in sys.modules])")
        done = subprocess.run((sys.executable, "-B", "-c", script), cwd=REPOSITORY, capture_output=True, text=True)
        self.assertEqual(done.stdout.strip(), "[]", done.stderr)

    def test_defaults_are_those_of_the_classes(self) -> None:
        self.assertEqual(SCHEMA.to_record(Physics()), SCHEMA.defaults)
        self.assertEqual(SCHEMA.difference(Physics(), files.resolve(None).physics), [])


if __name__ == "__main__":
    unittest.main()
