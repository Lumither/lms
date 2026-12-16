"""Dependencies point one way, importing LMS changes nothing around it, and names of results cover the code that made them."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from graphlib import TopologicalSorter
from pathlib import Path

from lms.engine import identity
from lms.workspace.paths import REPOSITORY
from tests.imports import imports, library, module_name, part
from tests.recordings import RECORDING, have_grid, have_recordings

# What each part of lms may import, itself aside. The order is the direction: nothing imports a part below its own line.
ALLOWED = {
    "configuration": set(),
    "frames": set(),
    "geometry": set(),
    "workspace": {"frames"},
    "interop": {"frames", "workspace"},
    "assets": {"configuration", "frames", "workspace"},
    "motion": {"assets", "frames", "geometry", "interop", "workspace"},
    "physics": {"assets", "configuration", "frames", "geometry", "interop", "motion", "workspace"},
    "preparation": {"assets", "frames", "motion", "workspace"},
    "engine": {"assets", "configuration", "frames", "interop", "motion", "physics", "workspace"},
    "metrics": {"engine", "frames", "geometry", "interop", "motion", "physics", "workspace"},
    "evaluation": {"assets", "engine", "preparation", "workspace"},
    "clip": {"assets", "engine", "evaluation", "frames", "interop", "motion", "physics", "preparation", "workspace"},
    "blender": {"assets", "configuration", "evaluation", "frames", "interop", "motion", "physics", "preparation", "workspace"},
    "__main__": {"assets", "clip", "evaluation", "physics", "preparation", "workspace"},
}
TYPES_ONLY = {("evaluation", "clip")}  # Evaluation looks at a Window, whose compare() opens an Evaluation
# The same inside physics. A domain's settings and algorithms share a folder, so here only modules are free of cycles.
PHYSICS = {
    "schema": set(),
    "contact": {"guides", "native", "parameters"},
    "hair": {"guides", "parameters"},
    "tie": {"guides", "parameters"},
    "cloth": {"composition", "contact", "guides", "native", "parameters"},
    "composition": {"cloth", "contact", "hair", "schema", "tie"},
    "parameters": {"composition"},
    "native": set(),
    "guides": set(),
    "rods": {"guides", "parameters"},
    "bones": {"cloth", "contact", "guides", "hair", "native", "parameters", "rods", "tie"},
    "presets": {"cloth", "composition", "contact", "hair", "tie"},
    "files": {"composition", "parameters", "presets"},
    "reference": {"composition", "files", "parameters", "presets", "schema"},
}


def misdirected(root: Path, allowed: dict[str, set[str]], inside: str = "lms") -> list[str]:
    """Imports between parts of a package that `allowed` does not have."""
    out = []
    for path in library(root):
        name = module_name(path, root)
        if (owner := part(name, inside)) is None:
            continue
        for found in imports(path, root):
            target = part(found.name, inside)
            if target is None or target == owner or (found.types_only and (owner, target) in TYPES_ONLY):
                continue
            if target not in allowed.get(owner, set()):
                out.append(f"{name} -> {found.name}")
    return out


def run(script: str, *, cwd: Path = REPOSITORY) -> str:
    done = subprocess.run((sys.executable, "-B", "-c", script), cwd=cwd, capture_output=True, text=True)
    if done.returncode:
        raise AssertionError(done.stderr)
    return done.stdout


class Directions(unittest.TestCase):
    def test_every_file_belongs_to_a_known_part(self) -> None:
        """So that a new or moved package cannot escape the rules below."""
        self.assertEqual({part(module_name(path)) for path in library()} - {None}, set(ALLOWED))
        in_physics = {part(module_name(path), "lms.physics") for path in library()} - {None}
        self.assertEqual(in_physics, set(PHYSICS))

    def test_dependencies_point_one_way(self) -> None:
        self.assertEqual(misdirected(REPOSITORY, ALLOWED), [])
        self.assertEqual(misdirected(REPOSITORY, PHYSICS, "lms.physics"), [])

    def test_no_cycle_hides_anywhere(self) -> None:
        """Neither between parts, where ALLOWED lists them in order, nor between modules, where imports inside functions count too."""
        order = list(ALLOWED)
        for name, uses in ALLOWED.items():
            self.assertTrue(all(order.index(used) < order.index(name) for used in uses), name)
        modules = {module_name(path): path for path in library()}
        graph = {name: {found.module(modules) for found in imports(path) if not found.types_only} - {None} for name, path in modules.items() if name != "lms"}
        self.assertGreater(sum(map(len, graph.values())), 200)
        TopologicalSorter(graph).prepare()  # raises CycleError, which names the modules

    def test_settings_never_import_algorithms(self) -> None:
        """The one rule inside the domains: what a composition imports is names, numbers and choices."""
        for path in library():
            if path.name == "settings.py" or module_name(path) in ("lms.physics.composition", "lms.physics.schema", "lms.physics.presets"):
                uses = [found.name for found in imports(path) if found.name.startswith("lms.")]
                heavy = [name for name in uses if name.split(".")[1] != "configuration" and part(name, "lms.physics") is None]
                self.assertEqual(heavy, [], path)

    def test_a_wrong_import_is_found_wherever_it_hides(self) -> None:
        """The checks themselves, on a package that breaks the rules in every way an import can be written."""
        wrong = {"physics/deep/er/a.py": "from lms.engine.run import Run", "physics/deep/b.py": "def f():\n    import lms.blender.eval",
                 "motion/c.py": "from ..engine import bake", "interop/d.py": "from lms import metrics",
                 "evaluation/__init__.py": "from .. import clip", "assets.py": "try:\n    import lms.physics.files\nexcept ImportError:\n    pass"}
        with tempfile.TemporaryDirectory() as folder:
            for name, text in wrong.items():
                path = Path(folder) / "lms" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")
            self.assertEqual(misdirected(Path(folder), ALLOWED), [
                "lms.assets -> lms.physics.files", "lms.evaluation -> lms.clip", "lms.interop.d -> lms.metrics", "lms.motion.c -> lms.engine.bake",
                "lms.physics.deep.b -> lms.blender.eval", "lms.physics.deep.er.a -> lms.engine.run.Run"])

    def test_the_library_stands_alone(self) -> None:
        for path in library():
            roots = {found.name.split(".")[0] for found in imports(path)}
            self.assertFalse(roots & {"experiments", "tests", "studio"}, path)
            self.assertNotIn(".reference/", path.read_text(encoding="utf-8"), path)
            if part(module_name(path)) != "blender":
                self.assertFalse(roots & {"bpy", "gpu", "blf", "mathutils"}, path)
            if part(module_name(path)) not in ("blender", "interop"):
                self.assertNotIn("numpy", roots, path)


# Modules that hold no algorithm: what they say about a simulation is in its recorded settings, inputs or frames.
DESCRIBES = {"lms.assets", "lms.configuration", "lms.engine.format", "lms.engine.identity", "lms.engine.run", "lms.motion.recording",
             "lms.physics.composition", "lms.physics.files", "lms.physics.parameters", "lms.physics.presets", "lms.physics.schema",
             "lms.physics.contact.settings", "lms.physics.cloth.settings", "lms.physics.hair.settings", "lms.physics.tie.settings"}
MEASURES = {"lms.physics.bones.diagnostics"}  # reads the finished simulation, which it cannot change


class Loading(unittest.TestCase):
    """What an import really loads, each in a fresh interpreter."""

    def test_public_names_load_no_solver(self) -> None:
        for statement in ("from lms import Clip, Window, Frames, Physics, Run, Evaluation", "from lms.assets import PatchworkStaccato, YYB10th",
                          "from lms.physics.presets import mesh_cloth; mesh_cloth()", "from lms.evaluation import Camera, Evaluation, Overlay, Renderer, View",
                          "from lms.evaluation.request import Request", "from lms.engine.identity import simulation_identity"):
            with self.subTest(statement), tempfile.TemporaryDirectory() as folder:
                loaded = run("import os, subprocess, sys, ctypes\nfrom pathlib import Path\n"
                             "def refuse(*a, **k): raise AssertionError('an import started work')\n"
                             "subprocess.Popen.__init__ = refuse; ctypes.CDLL.__init__ = refuse; Path.mkdir = refuse; os.replace = refuse\n"
                             f"sys.path.insert(0, {str(REPOSITORY)!r})\n{statement}\nprint(*sys.modules, sep='\\n')", cwd=Path(folder)).split()
                self.assertFalse({"torch", "bpy", "lms.physics.native", "lms.physics.guides"} & set(loaded))
                self.assertEqual([m for m in loaded if m.startswith(("lms.physics.bones", "lms.metrics", "lms.blender", "luminous"))], [])
                self.assertEqual(list(Path(folder).iterdir()), [])

    def test_blender_modules_load_without_torch(self) -> None:
        """Follow every import that Blender's modules run on being imported, at any depth; none may reach PyTorch."""
        sources = {module_name(path): path for path in library()}
        todo = [name for name in sources if part(name) == "blender"]
        self.assertGreater(len([name for name in todo if name.count(".") > 2]), 10)  # nested ones are included
        seen: set[str] = set()
        while todo:
            name = todo.pop()
            if name in seen:
                continue
            seen.add(name)
            parents = [".".join(name.split(".")[:k]) for k in range(1, name.count(".") + 1)]
            found = [f.name for f in imports(sources[name]) if not f.types_only and not (f.local and part(name) != "blender")]
            self.assertNotIn("torch", {f.split(".")[0] for f in found}, name)
            todo += [p for p in parents if p in sources] + [m for f in found for m in (f, f.rpartition(".")[0]) if m in sources]
        self.assertIn("lms.evaluation.request", seen)
        self.assertIn("lms.physics.composition", seen)

    def test_import_leaves_the_interpreter_alone(self) -> None:
        origins = run("import sys; before = list(sys.path)\n"
                      "import lms.clip, lms.metrics, lms.engine.bake\n"
                      "assert sys.path == before\n"
                      "print(*(m.__file__ for m in sys.modules.values() if getattr(m, '__file__', None)), sep='\\n')").splitlines()
        ours = [Path(o).relative_to(REPOSITORY) for o in origins if Path(o).is_relative_to(REPOSITORY)]
        self.assertEqual({p.parts[0] for p in ours} - {".venv"}, {"lms"})

    @have_recordings
    def test_a_stored_run_opens_without_torch(self) -> None:
        from lms.workspace.paths import SIMULATIONS

        runs = sorted(path for path in SIMULATIONS.glob("*.npz") if path.stem.count(".") == 0)
        if not runs:
            self.skipTest("no finished run")
        out = run(f"import sys; from lms import Run; r = Run.open({str(runs[0])!r}); print(r.frames, r.physics.solver, r.provenance.keys())\n"
                  "print('torch' in sys.modules, 'lms.physics.native' in sys.modules)")
        self.assertEqual(out.splitlines()[-1], "False False")


@have_recordings
class Identity(unittest.TestCase):
    """Names of results cover the code that makes them: what really runs is compared with the lists in lms/engine/identity.py."""

    def unnamed(self, loaded: list[str], listed: set[str]) -> set[str]:
        """Loaded modules that are neither listed nor known to change nothing. Package initializers only re-export settings."""
        sources = {module_name(path): path for path in library()}
        named = {module_name(REPOSITORY / name) for name in listed if name.startswith("lms/")}
        self.assertEqual({name for name in listed if not (REPOSITORY / name).is_file()}, set())
        return {m for m in loaded if m in sources and sources[m].name != "__init__.py" and part(m) != "workspace"} - named - DESCRIBES - MEASURES

    def bake(self, preset: str, *changes: str) -> tuple[list[str], set[str]]:
        quick = ["solver.settle=1", "solver.compensate=0", "solver.init_frames=1", *changes]
        out = run("import sys, tempfile; from pathlib import Path; from lms.engine.bake import bake; from lms.frames import Frames\n"
                  "from lms.physics.files import resolve; from lms.motion.recording import Recording\n"
                  f"run = bake(resolve({preset!r}, overrides={quick!r}).physics, Recording(Path({str(RECORDING.rig_motion)!r}), Path({str(RECORDING.surface)!r})), Frames(2596, 2598),\n"
                  "           cache_dir=Path(tempfile.mkdtemp()) / 'sims', log=lambda line: None)\n"
                  "print(*run.provenance['record']['code'])\nprint(*(m for m in sys.modules if m.startswith('lms.')))").splitlines()
        return out[1].split(), {name for name in out[0].split() if "/" in name}

    def test_a_lattice_bake_names_all_its_code(self) -> None:
        loaded, listed = self.bake("bone-lattice")
        self.assertIn("lms.physics.bones.solver", loaded)
        self.assertEqual(self.unnamed(loaded, listed), set())
        self.assertNotIn("lms.physics.cloth.mesh_garment", loaded)

    @have_grid
    def test_a_garment_bake_names_all_its_code(self) -> None:
        loaded, listed = self.bake("mesh-cloth", "garment.substeps=1", "garment.body_contact=grid")
        self.assertIn("lms.physics.contact.body_fields", loaded)
        self.assertEqual(self.unnamed(loaded, listed), set())

    def test_measurements_name_all_their_code(self) -> None:
        loaded = run("import sys, lms.metrics.frame_inspection, lms.metrics.crossings\nprint(*(m for m in sys.modules if m.startswith('lms.')))").split()
        self.assertEqual(self.unnamed(loaded, set(identity.MEASURING_SOURCES)), set())


if __name__ == "__main__":
    unittest.main()
