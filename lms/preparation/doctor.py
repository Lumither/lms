"""Reports whether this checkout can work, and the shortest command that repairs what is missing.

`make doctor` runs it with any Python at hand, `uv run lms doctor` with the project's.

Only looks: it never installs, builds, starts Blender, uses the network or writes a file.
Exits with 1 if something required is missing or outdated.
Optional tools and unprepared clips are reported without failing.
Runs in any Python from 3.11, since the project's own may not exist yet.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from lms.preparation.native_build import compiler
from lms.workspace import native_libraries
from lms.workspace.blender_process import MMD_TOOLS_VERSION, mmd_tools_installed
from lms.workspace.machine import (
    MANIFEST,
    REPOSITORY,
    Workspace,
    WorkspaceError,
    blender_library,
    blender_version,
    project_python,
    read_manifest,
    require_blender,
    resolve,
)

if TYPE_CHECKING:
    from lms.assets import Character, Motion

PREPARE = native_libraries.REPAIR


@dataclass(frozen=True)
class Finding:
    name: str
    state: str  # "ok", "missing", "outdated" or "unknown"
    detail: str
    repair: str = ""  # command or action; empty when nothing needs doing


def main() -> int:
    try:
        workspace = resolve()
    except WorkspaceError as error:
        print(f"error {error}")
        return 1
    print(f"checkout     {REPOSITORY}")
    for name in ("assets", "cache", "blender"):
        choice = getattr(workspace, name)
        print(f"{name:12} {choice.path if choice else 'not found'}" + (f"  [{choice.source}]" if choice else ""))
    broken = _section("Required", required(workspace))
    _section("Optional", optional(workspace))
    _section("Clips", clips())
    return 1 if broken else 0


def _section(title: str, findings: Iterator[Finding]) -> bool:
    """Print findings as they are made. Returns whether any is not ok."""
    print(f"\n{title}")
    bad = False
    for finding in findings:
        print(f"  {finding.state:9} {finding.name:27} {finding.detail}", flush=True)
        if finding.repair:
            print(f"  {'':9} {'':27} -> {finding.repair}")
        bad |= finding.state != "ok"
    return bad


def _run(*command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, cwd=REPOSITORY, capture_output=True, text=True, env=os.environ | {"UV_OFFLINE": "1"})


# ---------------------------------------------------------------------------
# What every workflow needs


def required(workspace: Workspace) -> Iterator[Finding]:
    yield from _python()
    yield _compiler()
    yield _blender(workspace)
    yield from _libraries(native_libraries.SOLVERS)
    yield _mmd_tools()
    yield _manifest(workspace)


def _python() -> Iterator[Finding]:
    uv = shutil.which("uv")
    if uv is None:
        yield Finding("uv", "missing", "not on PATH", "install uv: https://docs.astral.sh/uv/")
        return
    yield Finding("uv", "ok", f"{_run(uv, '--version').stdout.strip()}  {uv}")
    python = project_python()
    if not python.is_file():
        wanted = (REPOSITORY / ".python-version").read_text().strip()
        have = _run(uv, "python", "find", "--no-python-downloads", "--no-project", wanted)
        yield Finding("Python environment", "missing", str(python),
                      PREPARE if have.returncode == 0 else f"uvx uv@latest python install {wanted}, then {PREPARE}")
        return
    version = _run(str(python), "-c", "import platform; print(platform.python_version())")
    if version.returncode:
        yield Finding("Python environment", "outdated", f"{python} does not start", f"remove {python.parent.parent}, then {PREPARE}")
        return
    current = _run(uv, "sync", "--locked", "--inexact", "--check", "--no-python-downloads")
    yield Finding("Python environment", "ok" if current.returncode == 0 else "outdated", f"{version.stdout.strip()}  {python}",
                  "" if current.returncode == 0 else PREPARE)


def _compiler() -> Finding:
    if sys.platform != "darwin":
        return Finding("C++ compiler", "missing", "the kernels are built as macOS libraries; other systems are not supported")
    built = all(native_libraries.state(name) == "ok" for name in native_libraries.LIBRARIES)
    if _run("xcode-select", "-p").returncode:  # without this check, c++ would open an installer window
        if built:
            return Finding("C++ compiler", "ok", "absent, and not needed until a C++ source changes")
        return Finding("C++ compiler", "missing", "no command line tools", "xcode-select --install")
    try:
        version = compiler()
    except RuntimeError as error:
        return Finding("C++ compiler", "ok" if built else "missing", str(error))
    same = all(native_libraries.recorded_compiler(name) in (version, None) for name in native_libraries.LIBRARIES)
    return Finding("C++ compiler", "ok", version if same else f"{version}; changed since the libraries were built, preparing rebuilds them")


def _blender(workspace: Workspace) -> Finding:
    try:
        path = require_blender(workspace)
    except WorkspaceError as error:
        return Finding("Blender", "missing", str(error), "install Blender 5.2, or name it in local.toml")
    version = blender_version(path)
    if version is None:
        return Finding("Blender", "unknown", f"{path} tells its version only when run", PREPARE)
    if tuple(int(part) for part in version.split(".")[:2]) < (5, 2):
        return Finding("Blender", "outdated", f"{version}; 5.2 or newer is needed", "install Blender 5.2, or name it in local.toml")
    return Finding("Blender", "ok", version)


def _libraries(names: tuple[str, ...]) -> Iterator[Finding]:
    for name in names:
        library, found = native_libraries.LIBRARIES[name], native_libraries.state(name)
        if library.torch and not project_python().is_file():
            found = "unknown"
        yield Finding(library.file, found, library.purpose, "" if found == "ok" else PREPARE)


def _mmd_tools() -> Finding:
    found = mmd_tools_installed()
    return Finding("MMD Tools", "ok" if found else "missing", MMD_TOOLS_VERSION, "" if found else PREPARE)


def _manifest(workspace: Workspace) -> Finding:
    manifest = read_manifest()
    if not manifest:
        return Finding("manifest", "outdated" if MANIFEST.exists() else "missing",
                       "written for another place" if MANIFEST.exists() else str(MANIFEST), PREPARE)
    blender = str(workspace.blender.path) if workspace.blender else None
    current = manifest["blender"] == blender and Path(manifest["python"]).is_file() and (
        workspace.blender is None or manifest["blender_version"] == blender_version(workspace.blender.path))
    return Finding("manifest", "ok" if current else "outdated", str(MANIFEST), "" if current else PREPARE)


# ---------------------------------------------------------------------------
# What only some workflows need


def optional(workspace: Workspace) -> Iterator[Finding]:
    yield _metal()
    embree = blender_library(workspace.blender.path, "libembree4.dylib") if workspace.blender else Path("libembree4.dylib")
    yield Finding(embree.name, "ok" if embree.is_file() else "missing", "ray tracing on the CPU, from Blender")
    yield from _libraries(native_libraries.RENDERER)


def _metal() -> Finding:
    python = project_python()
    if not python.is_file():
        return Finding("Metal (MPS)", "unknown", "needs the Python environment")
    probe = _run(str(python), "-B", "-c", "import torch; print(torch.__version__, torch.backends.mps.is_available())")
    version, _, available = probe.stdout.strip().partition(" ")
    return Finding("Metal (MPS)", "ok" if available == "True" else "missing", f"torch {version or 'does not import'}, {platform.machine()}; "
                   "Luminous on the GPU")


# ---------------------------------------------------------------------------
# Clips


def clips() -> Iterator[Finding]:
    from lms import assets

    def described[T](kind: str, describe: Callable[[str], T]) -> Iterator[T | Finding]:
        for name in assets.known(kind):
            try:
                yield describe(name)
            except ValueError as error:
                yield Finding(name, "missing", str(error), f"edit configs/{kind}/{name}.toml")

    motions = list(described("motions", assets.motion))
    for character in described("characters", assets.character):
        if isinstance(character, Finding):
            yield character
            continue
        for motion in motions:
            yield motion if isinstance(motion, Finding) else _clip(character, motion)


def _clip(character: Character, motion: Motion) -> Finding:
    from lms.preparation import materials
    from lms.preparation.clip_files import ClipFiles

    clip = ClipFiles(character, motion, read_assets=False)
    if missing := clip.missing_assets():
        return Finding(clip.id, "missing", "no " + ", no ".join(map(str, missing)), "put the files there, or set LMS_ASSETS")
    if not clip.folder.exists():
        return Finding(clip.id, "missing", "not prepared here", clip.command)
    try:
        if None in clip.rig.record["inputs"].values():
            return Finding(clip.id, "unknown", "the assets have not been read since they or the checkout changed", clip.command)
        absent = [file.kind for file in (clip.rig, clip.surface, clip.player) if not file.path.exists()]
    except WorkspaceError as error:
        return Finding(clip.id, "unknown", str(error), PREPARE)
    prepared = materials.status(character)
    if prepared == "unknown":
        return Finding(clip.id, "unknown", "the textures have not been read since they or the checkout changed", clip.command)
    if prepared == "missing":
        absent.append("materials for Luminous")
    if absent:
        return Finding(clip.id, "missing", f"no current {', '.join(absent)}", clip.command)
    return Finding(clip.id, "ok", "recordings, player and materials are current")


if __name__ == "__main__":
    sys.exit(main())
