"""Prepares the toolchain: native libraries, MMD Tools and the record of what was found.

    uv run lms prepare

Finished parts are left alone, so running it again costs a second.
With UV_OFFLINE=1 nothing is downloaded and a missing file is an error that names it.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from lms.preparation import doctor, native_build
from lms.preparation.mmd_tools import install_mmd_tools
from lms.workspace import native_libraries
from lms.workspace.blender_process import MMD_TOOLS_VERSION
from lms.workspace.files import publish_text
from lms.workspace.machine import MANIFEST, WorkspaceError, blender_version, read_manifest, require_blender, resolve
from lms.workspace.paths import REPOSITORY

OLDEST_BLENDER = (5, 2)


def check_blender() -> str:
    """Run Blender once and return its version. Raises WorkspaceError if it does not start or is too old."""
    blender = require_blender(resolve())
    done = subprocess.run([str(blender), "--version"], capture_output=True, text=True)
    words = done.stdout.split()
    if done.returncode or words[:1] != ["Blender"]:
        raise WorkspaceError(f"{blender} did not report a Blender version: {(done.stderr or done.stdout).strip()[-200:]}")
    version = words[1]
    if tuple(int(part) for part in version.split(".")[:2]) < OLDEST_BLENDER:
        raise WorkspaceError(f"{blender} is Blender {version}; {'.'.join(map(str, OLDEST_BLENDER))} or newer is needed")
    return version


def record_tools(version: str | None = None) -> bool:
    """Write build/runtime.json, which Blender reads to find this Python.
    Returns whether anything changed. Run it with the project's interpreter."""
    workspace = resolve()
    blender = workspace.blender.path if workspace.blender else None
    manifest: dict[str, Any] = dict(
        root=str(REPOSITORY), python=sys.executable, python_version=sys.version.split()[0], torch=metadata.version("torch"),
        blender=str(blender) if blender else None,
        blender_version=version or (blender_version(blender) if blender else None), mmd_tools=MMD_TOOLS_VERSION)
    if manifest == read_manifest():
        return False
    publish_text(MANIFEST, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return True


def repair_moved_environment() -> bool:
    """Reinstall the environment's scripts if they still name the checkout's previous place. Returns whether they did."""
    folder = Path(sys.executable).parent
    script = folder / "autopep8"  # any script that starts by naming its interpreter
    if not script.is_file() or str(folder) in "".join(script.read_text(encoding="utf-8").splitlines()[:2]):
        return False
    uv = shutil.which("uv")
    if uv is None:
        raise WorkspaceError("The environment was moved and uv is needed to repair it")
    subprocess.run([uv, "sync", "--locked", "--inexact", "--reinstall"], cwd=REPOSITORY, check=True)
    return True


def main() -> int:
    """Prepare everything that needs no model or motion, then report what is there. Returns a process exit code."""
    def report(name: str, changed: bool) -> None:
        print(f"{name:14} {'updated' if changed else 'unchanged'}", flush=True)

    try:
        report("Python", repair_moved_environment())
        for name, library in native_libraries.LIBRARIES.items():
            report(library.file, native_build.build(name))
        version = check_blender()
        report("MMD Tools", install_mmd_tools())
        report("manifest", record_tools(version))
    except (WorkspaceError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"error {error}", file=sys.stderr)
        return 1
    print()
    return doctor.main()


if __name__ == "__main__":
    sys.exit(main())
