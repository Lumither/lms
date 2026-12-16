"""Opens a scene of any source, with the character on the stage. Independent of the renderer."""

from __future__ import annotations

from pathlib import Path

import addon_utils
import bpy

from lms.blender import camera
from lms.blender.building.staging import ROOT_SCALE, center_on_stage, find_textures
from lms.blender.playing import playback, scene_store


def open_scene(path: Path, source: str) -> bpy.types.Scene:
    """Open a .blend and place its character once, with the hips on the stage at the motion's first frame.

    A player or a Bullet bake is already placed and is left exactly there.
    Raises ValueError if a Bullet scene has no baked cache or was moved from its place."""
    addon_utils.enable("bl_ext.user_default.mmd_tools", default_set=True)
    bpy.ops.wm.open_mainfile(filepath=str(path.resolve()))
    find_textures()
    scene = bpy.context.scene
    root = next(o for o in scene.objects if o.mmd_type == "ROOT")
    staged = all(abs(s - ROOT_SCALE) < 1e-6 for s in root.scale)
    if source == "bullet":
        world = scene.rigidbody_world
        if not world or not world.enabled or not world.point_cache.is_baked:
            raise ValueError(f"{path.name} has no baked rigid bodies")
        if not staged:
            # Bullet stores world-space poses. Even a small root shift detaches the hair.
            raise ValueError("Scenes with baked Bullet physics must keep their original scale and position")
    elif not staged:
        root.scale = (ROOT_SCALE,) * 3
        center_on_stage(scene, root, scene_store.clip(scene).frames.first)
    scene[playback.SOURCE] = source
    camera.set_default_shot(scene)
    _plain_look(scene)
    return scene


def _plain_look(scene: bpy.types.Scene) -> None:
    """Textured solid shading for the viewport and F12, in the shape of the Luminous still."""
    render = scene.render
    render.engine = "BLENDER_WORKBENCH"
    render.resolution_x, render.resolution_y, render.resolution_percentage = 1200, 1800, 40
    scene.display.shading.color_type = "TEXTURE"
    scene.view_settings.view_transform = "Standard"
    for material in bpy.data.materials:  # Workbench shows the active texture node
        if material.node_tree and "mmd_base_tex" in material.node_tree.nodes:
            material.node_tree.nodes.active = material.node_tree.nodes["mmd_base_tex"]
