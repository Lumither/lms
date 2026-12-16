"""Compiled libraries are used only with the sources they came from. The compiler is a stand-in that copies its input."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lms.preparation import native_build
from lms.workspace import native_libraries
from lms.workspace.native_libraries import Library


class Freshness(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "src").mkdir()
        self.write("a.cpp", "int a;")
        self.write("a.h", "// shared")
        self.compiler("one", "cp a.cpp \"$out\"")
        library = Library("a.so", "src", ("a.cpp",), ("a.h",), ("-O3",), "a test")
        for target, value in (("REPOSITORY", self.root), ("FOLDER", self.root / "native"), ("RECORD", self.root / "native" / "build.json"),
                              ("LIBRARIES", {"a": library})):
            patch = mock.patch.object(native_libraries, target, value)
            patch.start()
            self.addCleanup(patch.stop)
        root = mock.patch.object(native_build, "REPOSITORY", self.root)
        root.start()
        self.addCleanup(root.stop)
        environment = mock.patch.dict(os.environ, {"CXX": str(self.root / "cxx")})
        environment.start()
        self.addCleanup(environment.stop)

    def write(self, name: str, text: str) -> None:
        (self.root / "src" / name).write_text(text)

    def compiler(self, version: str, action: str) -> None:
        script = self.root / "cxx"
        script.write_text(f'#!/bin/sh\n[ "$1" = --version ] && {{ echo {version}; exit; }}\n'
                          f'while [ $# -gt 0 ]; do [ "$1" = -o ] && out="$2"; shift; done\n{action}\n')
        script.chmod(0o755)

    def test_an_edit_makes_the_library_unusable_until_rebuilt(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "missing; run: uv run lms prepare"):
            native_libraries.require("a")
        self.assertTrue(native_build.build("a"))
        self.assertFalse(native_build.build("a"))
        for name in ("a.cpp", "a.h"):
            self.write(name, f"edited {name}")
            with self.assertRaisesRegex(FileNotFoundError, "outdated"):
                native_libraries.require("a")
            self.assertTrue(native_build.build("a"))
            native_libraries.require("a")

    def test_a_replaced_library_is_noticed(self) -> None:
        native_build.build("a")
        native_libraries.LIBRARIES["a"].path.write_text("something else")
        self.assertEqual(native_libraries.state("a"), "outdated")

    def test_another_compiler_rebuilds_but_does_not_block(self) -> None:
        native_build.build("a")
        self.compiler("two", "cp a.cpp \"$out\"")
        self.assertEqual(native_libraries.state("a"), "ok")
        self.assertTrue(native_build.build("a"))

    def test_a_failed_build_keeps_the_last_library(self) -> None:
        native_build.build("a")
        before = native_libraries.LIBRARIES["a"].path.read_bytes()
        self.write("a.cpp", "broken")
        self.compiler("one", "echo half > \"$out\"; exit 1")
        with self.assertRaises(subprocess.CalledProcessError):
            native_build.build("a")
        self.assertEqual(native_libraries.LIBRARIES["a"].path.read_bytes(), before)
        self.assertEqual(native_libraries.state("a"), "outdated")
        self.assertEqual(sorted(p.name for p in native_libraries.FOLDER.iterdir()), ["a.so", "build.json"])


if __name__ == "__main__":
    unittest.main()
