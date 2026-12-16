"""Opens one Blender on a request, after making sure that what it shows is prepared."""

from __future__ import annotations

import subprocess
import uuid
from pathlib import Path

from lms.evaluation.request import Renderer, Request
from lms.preparation import materials
from lms.preparation.mmd_tools import install_mmd_tools
from lms.workspace import blender_process, native_libraries
from lms.workspace.files import publish_text
from lms.workspace.paths import BUILD


def open_request(request: Request, *, background: bool = False, script: Path | None = None) -> None:
    """Open an Eval window and wait until it closes.

    Luminous needs its compiled libraries and the character's materials, which are written first if an input changed.
    Solid needs neither.
    For checks, background opens no window and quits at once, and script runs in the opened session.
    Raises FileNotFoundError if the scene or something prepared is missing, and CalledProcessError if Blender fails."""
    if not request.scene.is_file():
        raise FileNotFoundError(f"{request.scene} does not exist")
    install_mmd_tools()
    if request.renderer is Renderer.LUMINOUS:
        native_libraries.require("trace")
        materials.prepare(request.character, log=lambda line: None)
    path = BUILD / "requests" / f"eval-{uuid.uuid4().hex[:12]}.json"
    publish_text(path, request.to_json())
    try:
        subprocess.run(blender_process.command("eval", str(path), background=background, script=script), env=blender_process.environment(),
                       check=True)
    finally:
        path.unlink(missing_ok=True)
