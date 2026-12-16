"""Switches a session to the Luminous renderer. Nothing of Luminous is loaded before that."""

from __future__ import annotations

import sys

import bpy

from lms.preparation import materials
from lms.workspace import native_libraries
from lms.workspace.paths import REPOSITORY


def active(scene: bpy.types.Scene) -> bool:
    return scene.render.engine == "LUMINOUS_STUDIO"


def register() -> None:
    """Load the add-on from the checkout for this session, without installing it."""
    folder = str(REPOSITORY / "studio")
    if folder not in sys.path:
        sys.path.append(folder)
    import luminous_studio

    if not hasattr(bpy.types.Scene, "luminous"):
        luminous_studio.register()


def activate(scene: bpy.types.Scene) -> None:
    """Make Luminous the scene's renderer, keeping its camera.
    Raises RuntimeError, and changes nothing, if something it needs is not prepared or it cannot show this camera."""
    camera = scene.camera
    if camera is None or camera.data.type != "ORTHO":
        raise RuntimeError("Luminous needs an orthographic camera; choose the Eval shot")
    try:
        native_libraries.require("trace")
        materials.require()
        register()
        import luminous_studio

        luminous_studio.runtime()
        luminous_studio.configure(scene)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        raise RuntimeError(f"Luminous cannot start: {error}") from None
