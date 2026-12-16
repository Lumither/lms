"""Shots and viewport views.

The shot belongs to the scene: an orthographic camera named "Eval Camera", which F12 renders.
Navigation and following in a viewport belong to that viewport, and never move the shot.
Tracking is a constraint on the camera, so every way of reaching a frame gives the same picture.
"""

from __future__ import annotations

import difflib
import math

import bpy
from mathutils import Euler, Matrix, Vector

from lms.blender.playing.bone_playback import armature
from lms.evaluation.shots import DEFAULT_SHOT, ROTATIONS, Camera, View

NAME = "Eval Camera"
TRACK = "Eval Track"
DISTANCE = 10 / 3  # metres from the picture's centre; in this projection it only has to clear the character


def bone(scene: bpy.types.Scene, name_j: str) -> bpy.types.PoseBone:
    """The bone with this PMX name. Raises ValueError that suggests similar names."""
    names = {b.mmd_bone.name_j: b for b in armature(scene).pose.bones if b.mmd_bone.name_j}
    if name_j in names:
        return names[name_j]
    similar = difflib.get_close_matches(name_j, names, 4, 0.4) or [n for n in names if name_j and name_j[:1] in n][:4]
    raise ValueError(f"This character has no bone {name_j!r}" + (f"; similar: {', '.join(similar)}" if similar else ""))


def bone_names(scene: bpy.types.Scene) -> list[str]:
    return [b.mmd_bone.name_j for b in armature(scene).pose.bones if b.mmd_bone.name_j]


def _toward_viewer(rotation: tuple[float, float, float]) -> Vector:
    return _matrix(rotation) @ Vector((0, 0, DISTANCE))


def _matrix(rotation: tuple[float, float, float]) -> Matrix:
    return Euler([math.radians(a) for a in rotation]).to_matrix()


# ---------------------------------------------------------------------------
# The shot


class LMS_Shot(bpy.types.PropertyGroup):
    """The shot as edited in the panel. The camera object follows it."""

    def changed(self, _context: bpy.types.Context) -> None:
        if not self.hold:
            _move_camera(self.id_data)

    hold: bpy.props.BoolProperty()  # several values are being set at once
    tracking: bpy.props.BoolProperty(name="Track Bone", description="Keep the bone at the same place in the picture", update=changed)
    bone: bpy.props.StringProperty(name="Bone", description="PMX name", default="センター", update=changed,
                                   search=lambda self, context, text: [n for n in bone_names(context.scene) if text in n])
    rotation: bpy.props.FloatVectorProperty(name="Rotation", size=3, subtype="EULER", update=changed)
    height: bpy.props.FloatProperty(name="Distance (Visible Height)", description="Visible height. The projection is orthographic, "
                                    "so this takes the place of a distance", subtype="DISTANCE", min=0.02, soft_max=4, default=2.125, update=changed)
    offset: bpy.props.FloatVectorProperty(name="Offset", description="Centre of the picture, from the bone or from the stage origin",
                                          size=3, subtype="TRANSLATION", update=changed)
    problem: bpy.props.StringProperty()


def shot(scene: bpy.types.Scene) -> Camera:
    """The shot as it is now, to save or to restore later. Rounded to what Blender's single precision holds."""
    s = scene.lms_shot
    return Camera(s.bone if s.tracking else None, tuple(round(math.degrees(a), 4) for a in s.rotation), round(s.height, 7),
                  tuple(round(v, 7) for v in s.offset))


def set_shot(scene: bpy.types.Scene, wanted: Camera) -> None:
    """Use this shot for F12. Other cameras in the scene are left as they are.
    Raises ValueError, and changes nothing, if the character lacks the bone."""
    if wanted.bone is not None:
        bone(scene, wanted.bone)
    s = scene.lms_shot
    s.hold = True
    s.tracking = wanted.bone is not None
    if wanted.bone is not None:
        s.bone = wanted.bone
    s.rotation = [math.radians(a) for a in wanted.rotation]
    s.height, s.offset = wanted.height, wanted.offset
    s.hold = False
    _move_camera(scene)
    scene.camera = bpy.data.objects[NAME]


def set_default_shot(scene: bpy.types.Scene) -> None:
    """The full shot, unless the scene brings a camera of its own."""
    if scene.camera is None or scene.camera.name == NAME:
        set_shot(scene, DEFAULT_SHOT)


def _move_camera(scene: bpy.types.Scene) -> None:
    s, camera = scene.lms_shot, bpy.data.objects.get(NAME)
    if camera is None:
        camera = bpy.data.objects.new(NAME, bpy.data.cameras.new(NAME))
        camera.data.type = "ORTHO"
        camera.data.clip_start, camera.data.clip_end = 0.01, 10
        scene.collection.objects.link(camera)
    if track := camera.constraints.get(TRACK):
        camera.constraints.remove(track)
    s.problem = ""
    if s.tracking:
        try:
            target = bone(scene, s.bone)
        except ValueError as error:
            s.problem = str(error)
            return
        track = camera.constraints.new("COPY_LOCATION")
        track.name, track.target, track.subtarget, track.use_offset = TRACK, armature(scene), target.name, True
    rotation = tuple(math.degrees(a) for a in s.rotation)
    camera.rotation_euler = s.rotation
    camera.location = Vector(s.offset) + _toward_viewer(rotation)
    camera.data.ortho_scale = s.height


# ---------------------------------------------------------------------------
# One viewport


def look(space: bpy.types.SpaceView3D, view: View) -> None:
    """Turn this viewport to a named view."""
    space.region_3d.view_perspective = "ORTHO"
    space.region_3d.view_rotation = _matrix(ROTATIONS[view]).to_quaternion()


def follow(space: bpy.types.SpaceView3D, scene: bpy.types.Scene, name_j: str) -> None:
    """Keep the bone in the middle of this viewport. Raises ValueError for an unknown bone."""
    target = bone(scene, name_j)
    space.lock_object = armature(scene)
    space.lock_bone = target.name


def free(space: bpy.types.SpaceView3D, scene: bpy.types.Scene) -> None:
    """Stop following, and stay where the view is now."""
    if space.lock_object is not None and space.lock_bone:
        pose_bone = armature(scene).pose.bones.get(space.lock_bone)
        if pose_bone is not None:
            space.region_3d.view_location = armature(scene).matrix_world @ pose_bone.head
    space.lock_object = None


def shot_from_view(space: bpy.types.SpaceView3D, scene: bpy.types.Scene, region: bpy.types.Region) -> Camera:
    """The shot that shows what this viewport shows, still tracking the bone if the shot tracks one."""
    view = space.region_3d
    center = view.view_location
    if space.lock_object is not None and space.lock_bone:
        center = space.lock_object.matrix_world @ space.lock_object.pose.bones[space.lock_bone].head
    s = scene.lms_shot
    base = armature(scene).matrix_world @ bone(scene, s.bone).head if s.tracking else Vector((0, 0, 0))
    # Blender's orthographic view spans view_distance * sensor / lens across the longer side of the region.
    height = view.view_distance * 72 / space.lens * region.height / max(region.width, region.height)
    rotation = tuple(round(math.degrees(a), 4) for a in view.view_rotation.to_euler())
    return Camera(s.bone if s.tracking else None, rotation, height, tuple(round(v, 6) for v in center - base))
