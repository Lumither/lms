"""What Eval adds to Blender beyond the open scene: handlers, timers, drawing and background work.

All of it is registered once, and follows Blender when another file is opened in the same window.
"""

from __future__ import annotations

from typing import Any

import bpy

from lms.blender import drawing
from lms.blender.playing import playback, runs
from lms.blender.ui import bookmarks, panel, workbench
from lms.blender.workers import baking, measuring


def register() -> None:
    """Add panels and handlers. Calling it again changes nothing."""
    if hasattr(bpy.types.Scene, "lms_shot"):
        return
    workbench.register()
    panel.register()
    drawing.register()
    for handlers, handler in ((bpy.app.handlers.frame_change_pre, playback.on_frame), (bpy.app.handlers.load_pre, before_load),
                              (bpy.app.handlers.load_post, after_load)):
        if handler not in handlers:
            handlers.append(handler)


@bpy.app.handlers.persistent
def before_load(*_: Any) -> None:
    """The open scene is about to disappear: end its work, and forget its data."""
    baking.abandon()
    measuring.clear()
    drawing.clear()
    runs.keep_only(set())


@bpy.app.handlers.persistent
def after_load(*_: Any) -> None:
    """Play the run a saved Eval scene was showing."""
    scene = bpy.context.scene
    if playback.SOURCE not in scene:
        return
    workbench.read_windows(scene)
    bookmarks.load(scene, ())
    if path := playback.saved_path(scene):
        bpy.context.view_layer.update()  # Blender has not placed the character yet
        try:
            panel.show(scene, path)
        except (OSError, ValueError) as error:
            playback.forget(scene)
            print(f"playback  the saved run is not shown: {error}")
