"""The character in her bind pose, ready to light and render: `studio`. No motion and no physics."""

from __future__ import annotations

import bpy

from lms.blender import luminous


def main(_arguments: list[str]) -> int:
    luminous.register()
    if "FINISHED" not in bpy.ops.luminous.import_character():
        raise RuntimeError("The character could not be imported")
    if not bpy.app.background:
        bpy.app.timers.register(show_rendered, first_interval=0.5)
    return 0


def show_rendered() -> None:
    for area in bpy.context.window_manager.windows[0].screen.areas:
        if area.type == "VIEW_3D":
            area.spaces[0].shading.type = "RENDERED"
