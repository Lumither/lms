"""Starts Blender on one module of lms/blender/, away from the user's preferences and extensions."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from lms.workspace.machine import offline, require_blender, resolve
from lms.workspace.paths import BUILD, REPOSITORY

MMD_TOOLS_VERSION = "4.5.14"
ENTRY = REPOSITORY / "lms" / "blender" / "entry.py"
EXTENSIONS = BUILD / f"mmd_tools-{MMD_TOOLS_VERSION}"
LOGS = BUILD / "logs"


def mmd_tools_installed() -> bool:
    return (EXTENSIONS / "user_default" / "mmd_tools" / "blender_manifest.toml").is_file()


def command(*arguments: str, background: bool = False, script: Path | None = None) -> list[str]:
    """Run `lms.blender.<first argument>` with the rest as its arguments, then `script` in the same session.
    Raises WorkspaceError without a usable Blender."""
    return [str(require_blender(resolve())), "--factory-startup", "--python-exit-code", "1",
            *(["--offline-mode"] if offline() else []), *(["--background"] if background else []),
            "--python", str(ENTRY), *(["--python", str(script)] if script else []), "--", *arguments]


def environment(extensions: Path = EXTENSIONS) -> dict[str, str]:
    """Blender's environment with its own configuration folder, so nothing reaches the user's."""
    return os.environ | {"BLENDER_USER_EXTENSIONS": str(extensions), "BLENDER_USER_CONFIG": str(BUILD / "blender-config")}


def run_logged(arguments: list[str], name: str, extensions: Path = EXTENSIONS) -> None:
    """Run to completion with the output in build/logs/NAME.log.
    Raises RuntimeError with its last lines on failure."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = LOGS / f"{name}.log"
    with open(log, "w", encoding="utf-8") as out:
        done = subprocess.run(arguments, env=environment(extensions), stdout=out, stderr=subprocess.STDOUT)
    if done.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-8:])
        raise RuntimeError(f"Blender failed while making {name}; see {log}\n{tail}")
