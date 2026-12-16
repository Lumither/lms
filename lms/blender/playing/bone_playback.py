"""Puts a run's bones into their pose: local channels per frame, written on every frame change.

A whole clip has about 400 driven bones over 7450 frames.
As F-curves that would be tens of millions of keyframe points; here it is one float32 array.
Driven bones carry no F-curves and their rigid bodies are removed, so nothing else moves them.
"""

from __future__ import annotations

import bpy

from lms.blender.playing.runs import RunData


def armature(scene: bpy.types.Scene) -> bpy.types.Object:
    return next(o for o in scene.objects if o.type == "ARMATURE")


def apply(arm: bpy.types.Object, run: RunData, frame: int, muted: set[str]) -> None:
    """Pose the run's bones. Muted groups, and all of them outside the run, rest as without physics."""
    k = run.position(frame)
    for b, (name, group) in enumerate(zip(run.bones, run.groups)):
        bone = arm.pose.bones[name]
        if k is None or group in muted:
            bone.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
            bone.location = (0.0, 0.0, 0.0)
        else:
            bone.rotation_quaternion = run.rotation[k, b].tolist()
            bone.location = run.location[k, b].tolist()
