"""The character's size and place on the stage, shared by recordings, players and playback."""

from __future__ import annotations

from pathlib import Path

import bpy

from lms.workspace.paths import ASSETS

# The still uses 108 Luminous units per PMX unit, MMD Tools 0.08 m x 1200.
ROOT_SCALE = 108 / (0.08 * 1200)
# The still places the PMX origin at Luminous x = 681, depth 0: Blender (0.0533, 0).
STAGE = (64 / 1200, 0.0)


def center_on_stage(scene: bpy.types.Scene, root: bpy.types.Object, frame: int) -> None:
    """Move the root so that the hips stand on the stage at `frame`. Once per scene: recentring would hide foot drift."""
    arm = next(o for o in root.children_recursive if o.type == "ARMATURE")
    hips = next(pb for pb in arm.pose.bones if pb.mmd_bone.name_j == "下半身")
    scene.frame_set(frame)
    p = arm.matrix_world @ hips.head
    root.location.x += STAGE[0] - p.x
    root.location.y += STAGE[1] - p.y
    print(f"stage     hips at frame {frame} moved by ({STAGE[0] - p.x:+.3f}, {STAGE[1] - p.y:+.3f}) m")


def remember_textures() -> None:
    """Note each texture's place under the asset root, so that a scene still finds it after either one moves."""
    for image in bpy.data.images:
        path = Path(bpy.path.abspath(image.filepath)).resolve()
        if image.filepath and path.is_relative_to(ASSETS.resolve()):
            image["lms_asset"] = path.relative_to(ASSETS.resolve()).as_posix()


def find_textures() -> None:
    """Point remembered textures at the current asset root. Other images keep their paths."""
    for image in bpy.data.images:
        if "lms_asset" in image:
            image.filepath = str(ASSETS / image["lms_asset"])
