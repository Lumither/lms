"""Machine choices: where assets and results live, which Blender runs, and which Python bakes.

Each choice comes from the first source that has one: an environment variable (also set by command options),
`local.toml` in the repository, then a default.
An explicit choice is never replaced by another one that happens to work.

    python -m lms.workspace.machine blender     # print one resolved path

Standard library only; runs in Blender's Python and in any Python from 3.11.
"""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import sys
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
BUILD = REPOSITORY / "build"  # rebuilt at any time by `uv run lms prepare`
MANIFEST = BUILD / "runtime.json"

# Setting in local.toml: the environment variable that overrides it.
OVERRIDES = {"assets": "LMS_ASSETS", "cache": "LMS_CACHE", "blender": "BLENDER"}
DEFAULTS = {"assets": "assets", "cache": "gen/cache"}
BLENDER_PLACES = ("/Applications/Blender.app/Contents/MacOS/Blender", "~/Applications/Blender.app/Contents/MacOS/Blender")
# Set by Blender for its own interpreter; they would break another one.
BLENDER_ONLY = ("PYTHONHOME", "PYTHONPATH", "PYTHONEXECUTABLE", "__PYVENV_LAUNCHER__")


class WorkspaceError(ValueError):
    """A machine choice that cannot be used, with what to change."""


@dataclass(frozen=True)
class Choice:
    path: Path
    source: str  # "BLENDER", "local.toml", "default" or "found"


@dataclass(frozen=True)
class Workspace:
    assets: Choice  # character and motion files, never written
    cache: Choice  # recordings, scenes, simulations and fields: expensive, may be shared between checkouts
    blender: Choice | None  # None if nothing was chosen and nothing found


def resolve(repository: Path = REPOSITORY, environment: Mapping[str, str] = os.environ) -> Workspace:
    """Read the choices without checking that the paths exist. Raises WorkspaceError for a malformed local.toml."""
    local = _read_local(repository / "local.toml")

    def chosen(name: str) -> Choice | None:
        if text := environment.get(OVERRIDES[name]):
            return Choice(_absolute(text, repository, command=name == "blender"), OVERRIDES[name])
        if name in local:
            return Choice(_absolute(local[name], repository, command=name == "blender"), "local.toml")
        return None

    def folder(name: str) -> Choice:
        return chosen(name) or Choice(repository / DEFAULTS[name], "default")

    return Workspace(folder("assets"), folder("cache"), chosen("blender") or _find_blender())


def _read_local(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    try:
        values = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise WorkspaceError(f"{path}: {error}") from None
    wrong = [name for name, value in values.items() if name not in OVERRIDES or not isinstance(value, str) or not value]
    if wrong:
        raise WorkspaceError(f"{path}: {', '.join(wrong)} not understood; it may set {', '.join(OVERRIDES)} to a path")
    return values


def _absolute(text: str, repository: Path, *, command: bool) -> Path:
    """Relative paths start at the repository, so they mean the same in every working directory.
    A bare command name is looked up on PATH and otherwise kept, to be reported as missing."""
    if command and os.sep not in text:
        return Path(shutil.which(text) or text)
    return repository / Path(text).expanduser()


def _find_blender() -> Choice | None:
    places = [Path(place).expanduser() for place in BLENDER_PLACES]
    on_path = shutil.which("blender")
    found = next((place for place in places if place.is_file()), Path(on_path) if on_path else None)
    return Choice(found, "found") if found else None


def require_blender(workspace: Workspace) -> Path:
    """The Blender executable. Raises WorkspaceError if none was found or the chosen one is not a program."""
    if workspace.blender is None:
        raise WorkspaceError("Blender was not found; set BLENDER or `blender` in local.toml to its executable")
    path = workspace.blender.path
    if not path.is_file() or not os.access(path, os.X_OK):
        raise WorkspaceError(f"{workspace.blender.source} names {path}, which is not a program; "
                             "on macOS the executable is Blender.app/Contents/MacOS/Blender")
    return path


def blender_version(blender: Path) -> str | None:
    """Version of an installation, read without starting it, or None where only running it would tell."""
    bundle = blender.resolve().parent.parent / "Info.plist"
    if bundle.is_file():
        return str(plistlib.loads(bundle.read_bytes()).get("CFBundleShortVersionString"))
    manifest = read_manifest()
    return manifest.get("blender_version") if manifest.get("blender") == str(blender) else None


def blender_library(blender: Path, name: str) -> Path:
    """A library shipped inside Blender, such as libembree4.dylib."""
    return blender.resolve().parent.parent / "Resources" / "lib" / name


def embree_library() -> str:
    """The ray tracing library the renderers load: EMBREE_LIBRARY, or the one inside Blender."""
    return os.environ.get("EMBREE_LIBRARY") or str(blender_library(require_blender(resolve()), "libembree4.dylib"))


# ---------------------------------------------------------------------------
# What the last preparation found


def read_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    """The tools recorded by the last preparation; empty if there was none or the checkout has moved since."""
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return manifest if isinstance(manifest, dict) and manifest.get("root") == str(path.parent.parent) else {}


def project_python() -> Path:
    """The interpreter that runs Torch, named inside its virtual environment.
    Following its symlink would lose the installed packages."""
    recorded = Path(read_manifest().get("python", ""))
    return recorded if recorded.is_file() else REPOSITORY / ".venv" / "bin" / "python"


def worker_environment() -> dict[str, str]:
    """This process's environment for a program outside Blender, without what Blender sets for its own interpreter."""
    return {name: value for name, value in os.environ.items() if name not in BLENDER_ONLY}


def offline() -> bool:
    """Whether nothing may use the network. uv reads the same variable."""
    return os.environ.get("UV_OFFLINE", "").lower() in ("1", "true", "yes")


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in OVERRIDES:
        print(f"usage: python -m lms.workspace.machine {{{','.join(OVERRIDES)}}}", file=sys.stderr)
        return 2
    try:
        workspace = resolve()
        print(require_blender(workspace) if sys.argv[1] == "blender" else getattr(workspace, sys.argv[1]).path)
    except WorkspaceError as error:
        print(f"error {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
