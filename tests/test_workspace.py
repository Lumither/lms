"""Where machine choices come from, and what preparing and inspecting may touch."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lms.preparation import mmd_tools
from lms.workspace import machine
from lms.workspace.files import pending
from lms.workspace.machine import WorkspaceError, blender_version, read_manifest, require_blender, resolve


class Folder(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()


class Choices(Folder):
    def local(self, text: str) -> None:
        (self.root / "local.toml").write_text(text, encoding="utf-8")

    def test_environment_then_local_file_then_default(self) -> None:
        self.assertEqual(resolve(self.root, {}).cache, machine.Choice(self.root / "gen/cache", "default"))
        self.local('cache = "big disk/ミク"')
        self.assertEqual(resolve(self.root, {}).cache, machine.Choice(self.root / "big disk/ミク", "local.toml"))
        self.assertEqual(resolve(self.root, {"LMS_CACHE": "/elsewhere"}).cache, machine.Choice(Path("/elsewhere"), "LMS_CACHE"))
        self.assertEqual(resolve(self.root, {"LMS_CACHE": ""}).cache.source, "local.toml")

    def test_relative_paths_start_at_the_checkout(self) -> None:
        before = os.getcwd()
        self.addCleanup(os.chdir, before)
        os.chdir("/")
        self.assertEqual(resolve(self.root, {"LMS_ASSETS": "../models"}).assets.path, self.root / "../models")

    def test_bad_local_file_is_an_error(self) -> None:
        for text in ("blendr = '/x'", "cache = 3", "cache = ''", "cache = "):
            self.local(text)
            with self.subTest(text), self.assertRaises(WorkspaceError):
                resolve(self.root, {})

    def test_bad_blender_is_reported_not_replaced(self) -> None:
        for choice in ("/nowhere/Blender", "no-such-blender", str(self.root)):
            with self.subTest(choice), self.assertRaisesRegex(WorkspaceError, "BLENDER names"):
                require_blender(resolve(self.root, {"BLENDER": choice}))

    def test_version_is_read_without_starting_blender(self) -> None:
        program = self.root / "My Blender.app/Contents/MacOS/Blender"
        program.parent.mkdir(parents=True)
        program.write_text("#!/bin/sh\nexit 1\n")
        (program.parent.parent / "Info.plist").write_text(
            '<?xml version="1.0"?><plist version="1.0"><dict><key>CFBundleShortVersionString</key><string>9.8.7</string></dict></plist>')
        self.assertEqual(blender_version(program), "9.8.7")


class Manifest(Folder):
    def test_a_moved_checkout_ignores_its_manifest(self) -> None:
        path = self.root / "build/runtime.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"root": str(self.root), "python": "p"}))
        self.assertEqual(read_manifest(path)["python"], "p")
        moved = self.root / "moved"
        moved.mkdir()
        path.parent.rename(moved / "build")
        self.assertEqual(read_manifest(moved / "build/runtime.json"), {})

    def test_the_interpreter_stays_inside_its_environment(self) -> None:
        self.assertEqual(machine.project_python().parent.parent.name, Path(sys.prefix).name)


class Publishing(Folder):
    def test_a_failure_keeps_the_last_good_file(self) -> None:
        path = self.root / "a.txt"
        path.write_text("good")
        with self.assertRaises(KeyboardInterrupt), pending(path) as out:
            out.write_text("half")
            raise KeyboardInterrupt
        self.assertEqual([(p.name, p.read_text()) for p in self.root.iterdir()], [("a.txt", "good")])


class MmdTools(Folder):
    def test_offline_names_the_missing_archive(self) -> None:
        with (mock.patch.object(mmd_tools, "DOWNLOADS", self.root), mock.patch.object(mmd_tools.legacy, "MMD_TOOLS_ARCHIVES", self.root),
              mock.patch.dict(os.environ, {"UV_OFFLINE": "1"}), mock.patch.object(mmd_tools.subprocess, "run") as run,
              self.assertRaisesRegex(WorkspaceError, mmd_tools.ARCHIVE)):
            mmd_tools._mmd_tools_archive()
        run.assert_not_called()

    def test_a_damaged_archive_is_not_used(self) -> None:
        (self.root / mmd_tools.ARCHIVE).write_bytes(b"not a zip")
        with (mock.patch.object(mmd_tools, "DOWNLOADS", self.root), mock.patch.object(mmd_tools.legacy, "MMD_TOOLS_ARCHIVES", self.root),
              mock.patch.dict(os.environ, {"UV_OFFLINE": "1"}), self.assertRaises(WorkspaceError)):
            mmd_tools._mmd_tools_archive()


class CommandLine(unittest.TestCase):
    def test_options_reach_child_processes(self) -> None:
        script = ("import sys, os; from unittest import mock; from lms import __main__ as cli\n"
                  "cli.view_scene = lambda args: print(os.environ['BLENDER'], __import__('lms.workspace.paths', fromlist=['x']).CACHE) or 0\n"
                  "sys.argv = ['lms', '--blender', '/my blender', '--cache', '/c d', 'view', 'x.blend']; cli.main()")
        done = subprocess.run((sys.executable, "-B", "-c", script), cwd=machine.REPOSITORY, capture_output=True, text=True)
        self.assertEqual(done.stdout.strip(), "/my blender /c d", done.stderr)


if __name__ == "__main__":
    unittest.main()
