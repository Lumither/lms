"""What names a recording or scene, and what a failed build leaves behind. Blender is replaced by a stand-in."""

from __future__ import annotations

import os
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from unittest import mock

from lms import assets
from lms.assets import YYB_RIG, Character, Motion, Pivots, from_json
from lms.configuration import ConfigError
from lms.frames import Frames
from lms.preparation import clip_files, clips
from lms.preparation.clip_files import SOURCES, ClipFiles
from lms.workspace import blender_process
from lms.workspace.paths import REPOSITORY
from tests.imports import imports, library, module_name, part

MODEL, MOTION = "モデル/ミク 10th.pmx", "踊り/one.vmd"
MIKU = Character(id="yyb-10th", name="ミク", file=MODEL, rig=YYB_RIG)
ONE = Motion(id="one", name="一", file=MOTION, pivots=Pivots.ALIGNED, windows={"spin": Frames(3, 5)})  # only a value: no file describes it


class Fixture(unittest.TestCase):
    """A workspace with tiny assets, two motions and a Blender that only writes its output file."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.write("configs/motions/two.toml", 'motion = "two.vmd"\n')
        for name in (MODEL, MOTION, "two.vmd"):
            self.write(f"assets/{name}", name)
        for source in {s for sources in SOURCES.values() for s in sources}:
            self.write(source, (REPOSITORY / source).read_text(encoding="utf-8"))
        blender = self.root / "Blender"
        blender.write_text("#!/bin/sh\n")
        blender.chmod(0o755)
        for target, name, value in ((assets, "ASSETS", self.root / "assets"), (assets, "CONFIGS", self.root / "configs"),
                                    (clip_files, "CLIPS", self.root / "cache dir/clips"), (clip_files, "REPOSITORY", self.root),
                                    (blender_process, "LOGS", self.root / "logs"),
                                    (clip_files, "blender_version", lambda path: "5.2.3"),
                                    (clips, "install_mmd_tools", lambda: False),
                                    (clips.materials, "prepare", lambda *_: Path()),
                                    (blender_process, "run_logged", self.build)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        environment = mock.patch.dict(os.environ, {"BLENDER": str(blender)})
        environment.start()
        self.addCleanup(environment.stop)
        self.built: list[str] = []

    def write(self, name: str, text: str) -> None:
        (self.root / name).parent.mkdir(parents=True, exist_ok=True)
        (self.root / name).write_text(text, encoding="utf-8")

    def build(self, command: list[str], name: str) -> None:
        out = next(Path(a) for a in command if ".partial." in a)
        out.write_text(name)
        self.built.append(name.partition("-")[0])

    def prepare(self, motion: Motion | None = None) -> list[str]:
        """Kinds built by one preparation."""
        self.built.clear()
        clips.prepare_clip(MIKU, motion or ONE, log=lambda line: None)
        return list(self.built)


class Reuse(Fixture):
    def test_second_preparation_builds_nothing(self) -> None:
        self.assertEqual(self.prepare(), ["rig", "player", "surface"])
        times = {p: p.stat().st_mtime_ns for p in (self.root / "cache dir").rglob("*") if p.is_file()}
        self.assertEqual(self.prepare(), [])
        self.assertEqual({p: p.stat().st_mtime_ns for p in times}, times)

    def test_a_changed_motion_rebuilds_only_its_clip(self) -> None:
        self.prepare(ONE)
        self.prepare(assets.motion("two"))
        before = ClipFiles(MIKU, ONE).rig.path
        self.write(f"assets/{MOTION}", "new choreography")
        wanted = ClipFiles(MIKU, ONE).rig
        self.assertNotEqual(wanted.path, before)
        self.assertEqual(wanted.difference(), "changed: motion")
        self.assertEqual(self.prepare(assets.motion("two")), [])
        self.assertEqual(self.prepare(ONE), ["rig", "player", "surface"])
        self.assertTrue(before.exists())

    def test_only_the_edited_exporter_counts(self) -> None:
        self.prepare()
        self.write("lms/blender/stage.py", "lights = 'brighter'")
        self.assertEqual(self.prepare(), [])
        self.write("lms/blender/building/record_surface.py", "changed")
        self.assertEqual(self.prepare(), ["surface"])

    def test_tools_and_pivots_count(self) -> None:
        clip = ClipFiles(MIKU, ONE)
        names = {clip.rig.path, clip.motion_scene(Pivots.ALIGNED).path, clip.motion_scene(Pivots.STOCK).path,
                 clip.bullet_scene(Frames(3, 5), 60).path, clip.bullet_scene(Frames(3, 5), 10).path, clip.bullet_scene(None, 60).path}
        self.assertEqual(len(names), 6)
        with mock.patch.object(clip_files, "blender_version", lambda path: "5.3.0"):
            self.assertNotEqual(ClipFiles(MIKU, ONE).rig.path, clip.rig.path)

    def test_records_name_no_machine_path(self) -> None:
        clip = ClipFiles(MIKU, ONE)
        for file in (clip.rig, clip.surface, clip.player):
            self.assertNotIn(str(self.root), str(file.record))


class Values(Fixture):
    def test_blender_receives_the_definition_itself(self) -> None:
        """A motion that exists only in a script reaches the other process whole."""
        commands: list[list[str]] = []

        def build(command: list[str], name: str) -> None:
            commands.append(command)
            self.build(command, name)

        with mock.patch.object(blender_process, "run_logged", build):
            self.prepare()
        for command in commands[:2]:  # the surface is recorded from the player, which holds the clip
            self.assertEqual(from_json(command[command.index("--clip") + 1]), (MIKU, ONE))

    def test_names_for_people_do_not_rebuild(self) -> None:
        self.prepare()
        renamed = Motion(id=ONE.id, name="another name", file=ONE.file, pivots=ONE.pivots, windows={"late": Frames(90, 99)})
        self.assertEqual(self.prepare(renamed), [])

    def test_an_undescribed_clip_says_how_to_prepare_it(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "prepare_clip\\(character, motion\\)"):
            ClipFiles(MIKU, ONE).recording()


class Failure(Fixture):
    def test_failed_and_interrupted_builds_keep_earlier_files(self) -> None:
        self.prepare()
        files = sorted((self.root / "cache dir").rglob("*.*"))
        self.write(f"assets/{MOTION}", "new choreography")

        def half_written(command: list[str], name: str) -> None:
            self.build(command, name)
            raise error

        for error in (RuntimeError("Blender failed"), KeyboardInterrupt()):
            with (self.subTest(error), mock.patch.object(blender_process, "run_logged", half_written), self.assertRaises(type(error))):
                self.prepare()
            self.assertEqual(sorted((self.root / "cache dir").rglob("*.*")), files)

    def test_missing_motion_file_is_named(self) -> None:
        (self.root / "assets" / MOTION).unlink()
        with self.assertRaisesRegex(FileNotFoundError, "one.vmd"):
            self.prepare()

    def test_unprepared_clip_names_the_command(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "prepare-clip yyb-10th two"):
            ClipFiles(MIKU, assets.motion("two")).recording()


class Descriptions(Fixture):
    def test_windows_belong_to_the_motion(self) -> None:
        self.assertEqual(ONE.frames("spin"), Frames(3, 5))
        self.assertEqual(assets.motion("two").frames("7-9"), Frames(7, 9))
        with self.assertRaisesRegex(ValueError, "nor a window of two"):
            assets.motion("two").frames("spin")

    def test_other_rigs_are_refused(self) -> None:
        self.write("configs/characters/other.toml", 'model = "x.pmx"\n[binding]\n' + "".join(
            f"{name} = {list(value) if isinstance(value, tuple) else value}\n" for name, value in asdict(replace(YYB_RIG, skirt_rows=5)).items()))
        with self.assertRaisesRegex(ConfigError, "not supported"):
            assets.character("other")

    def test_bad_descriptions_are_refused(self) -> None:
        for text in ('motion = "/abs.vmd"', 'motion = "../up.vmd"', 'motion = "a.vmd"\npivot = "stock"', 'motion = "a.vmd"\npivots = "bent"',
                     'motion = "a.vmd"\n[windows]\na = "9-3"', "", "motion ="):
            self.write("configs/motions/bad.toml", text)
            with self.subTest(text), self.assertRaises(ConfigError):
                assets.motion("bad")


class Sources(unittest.TestCase):
    # Read by exporters without changing what they export: values that are recorded with the file, and names of places.
    IRRELEVANT = {"lms.assets", "lms.configuration", "lms.frames", "lms.motion.recording", "lms.preparation.clip_files",
                  "lms.physics.composition", "lms.physics.files", "lms.physics.parameters", "lms.physics.presets", "lms.physics.schema",
                  "lms.physics.contact.settings", "lms.physics.cloth.settings", "lms.physics.hair.settings", "lms.physics.tie.settings"}
    # scenes.py holds every scene kind, so plain motion and Bullet import what only the player uses.
    UNUSED = {"lms.blender.building.read_rig", "lms.blender.playing.scene_store", "lms.interop.rig_snapshot", "lms.motion.character"}

    def test_every_imported_module_is_listed_or_irrelevant(self) -> None:
        """Follow imports from each exporter, so that a new dependency cannot be forgotten."""
        modules = {module_name(path): path for path in library()}
        for kind, sources in SOURCES.items():
            listed = {module_name(REPOSITORY / source) for source in sources}
            self.assertLessEqual(listed, set(modules))
            seen, todo = set(), [name for name in listed if part(name) == "blender"]
            while todo:
                if (name := todo.pop()) not in seen:
                    seen.add(name)
                    todo += [module for found in imports(modules[name]) if (module := found.module(modules))]
            code = {name for name in seen if modules[name].name != "__init__.py" and part(name) != "workspace"}
            with self.subTest(kind):
                self.assertEqual(code - listed - self.IRRELEVANT - (self.UNUSED if kind != "player" else set()), set())


if __name__ == "__main__":
    unittest.main()
