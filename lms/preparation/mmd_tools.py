"""Installs the pinned MMD Tools release into build, away from the user's extensions."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
from pathlib import Path

from lms.workspace import blender_process, legacy
from lms.workspace.blender_process import MMD_TOOLS_VERSION, mmd_tools_installed
from lms.workspace.files import pending
from lms.workspace.machine import WorkspaceError, offline, require_blender, resolve
from lms.workspace.paths import BUILD

ARCHIVE = f"mmd_tools-v{MMD_TOOLS_VERSION}-bl4.2.zip"
ARCHIVE_SHA256 = "ed3b78184ae9862be0df04e2e147803d011ad067edd8c31029c92fb719e19a6f"
ARCHIVE_URL = f"https://github.com/MMD-Blender/blender_mmd_tools/releases/download/v{MMD_TOOLS_VERSION}/{ARCHIVE}"
DOWNLOADS = BUILD / "downloads"


def install_mmd_tools() -> bool:
    """Install the pinned extension into build, for our Blender sessions only. Returns whether there was work to do."""
    if mmd_tools_installed():
        return False
    archive = _mmd_tools_archive()
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mmd_tools-", dir=BUILD) as folder:
        blender = str(require_blender(resolve()))
        blender_process.run_logged([blender, "--factory-startup", "--background", "--offline-mode", "--command", "extension",
                                    "install-file", "-r", "user_default", str(archive)], "mmd-tools", Path(folder))
        if not (Path(folder) / "user_default" / "mmd_tools" / "blender_manifest.toml").is_file():
            raise RuntimeError(f"Blender did not install MMD Tools; see {blender_process.LOGS / 'mmd-tools.log'}")
        _publish_folder(Path(folder), blender_process.EXTENSIONS)
    return True


def _publish_folder(complete: Path, final: Path) -> None:
    """Move a complete folder to its name. Another process may have published the same one first."""
    try:
        complete.rename(final)
    except OSError:
        if not mmd_tools_installed():
            raise
    else:
        complete.mkdir()  # its owner removes it


def _mmd_tools_archive() -> Path:
    """The verified release archive: downloaded earlier, or now."""
    for folder in (DOWNLOADS, legacy.MMD_TOOLS_ARCHIVES):
        if (folder / ARCHIVE).is_file() and _sha256(folder / ARCHIVE) == ARCHIVE_SHA256:
            return folder / ARCHIVE
    if offline():
        raise WorkspaceError(f"MMD Tools {MMD_TOOLS_VERSION} is not downloaded; put {ARCHIVE} in {DOWNLOADS} or prepare without UV_OFFLINE=1")
    with pending(DOWNLOADS / ARCHIVE) as download:
        subprocess.run(["curl", "-sSfL", "-o", str(download), ARCHIVE_URL], check=True)
        if _sha256(download) != ARCHIVE_SHA256:
            raise WorkspaceError(f"{ARCHIVE_URL} does not have the expected SHA-256 {ARCHIVE_SHA256}")
    return DOWNLOADS / ARCHIVE


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
