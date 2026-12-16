"""What the open scene plays: which source, which frames it covers, which of them are reviewed.

The scene owns all of it. Its playhead and preview range are the ones Blender shows;
the active run is named by a custom property, and its arrays are in lms/blender/playing/runs.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bpy

from lms.blender.playing import bone_playback, garment_playback, keyed_scenes, overlays, runs, scene_store
from lms.blender.playing.bone_playback import armature
from lms.blender.playing.runs import RunData
from lms.frames import Frames
from lms.interop.rig_comparison import same_motion

SOURCE = "lms_source"  # "motion", "bullet", "keyed" or "run"
ACTIVE = "xpbd_cache_abs"  # names in saved scenes
RELATIVE = "xpbd_cache"
MUTED = "xpbd_cache_muted"
GARMENT_PART = "garment"


@dataclass(frozen=True)
class Source:
    kind: str
    name: str
    coverage: Frames  # frames it can show, both ends included


def current(scene: bpy.types.Scene) -> RunData | None:
    """The run the scene plays. Reads nothing."""
    return runs.loaded(scene.get(ACTIVE, ""))


def source(scene: bpy.types.Scene) -> Source:
    run = current(scene)
    if run is not None:
        return Source("run", run.name, run.frames)
    kind = scene.get(SOURCE, "motion")
    if kind == "bullet":
        cache = scene.rigidbody_world.point_cache
        return Source(kind, "Bullet rigid bodies", Frames(cache.frame_start, cache.frame_end))
    if kind == "keyed":
        stored = scene_store.stored(scene)
        return Source(kind, "Motion saved in the scene", Frames(*stored["window"]) if stored else Frames(scene.frame_start, scene.frame_end))
    return Source("motion", "Motion without physics", scene_store.clip(scene).frames)


def review(scene: bpy.types.Scene) -> Frames:
    """The looped frames, both ends included."""
    if scene.use_preview_range:
        return Frames(scene.frame_preview_start, max(scene.frame_preview_start, scene.frame_preview_end))
    return Frames(scene.frame_start, max(scene.frame_start, scene.frame_end))


def set_review(scene: bpy.types.Scene, frames: Frames) -> None:
    """Loop these frames. The character, the camera and the playhead stay where they are."""
    scene.use_preview_range = True
    scene.frame_preview_end = max(scene.frame_preview_end, frames.last)  # Blender clamps the start to the old end
    scene.frame_preview_start, scene.frame_preview_end = frames.first, frames.last


def go_to(scene: bpy.types.Scene, frame: int) -> None:
    """Move the playhead. Raises ValueError where the source has nothing to show."""
    playing = source(scene)
    if not playing.coverage.first <= frame <= playing.coverage.last:
        raise ValueError(f"Frame {frame} is outside {playing.name}, which covers {playing.coverage}")
    scene.frame_set(frame)


# ---------------------------------------------------------------------------
# Runs


def saved_path(scene: bpy.types.Scene) -> Path | None:
    """The run a scene was saved with: beside the .blend if the project moved, else where it was attached."""
    if not scene.get(RELATIVE):
        return None
    beside = (Path(bpy.data.filepath).parent / scene[RELATIVE]).resolve()
    return beside if bpy.data.filepath and beside.exists() else Path(scene[ACTIVE])


def attach(scene: bpy.types.Scene, path: Path, rig_recording: Path, preview: Frames | None = None, expected: Frames | None = None) -> None:
    """Play another run. Playhead, review range, camera, view and muted parts stay as they are.

    preview sets the review range, and moves a playhead outside it to its start.
    expected demands exactly those simulated frames.
    Raises ValueError, and changes nothing, if the run is incomplete, belongs to another rig or body,
    or was simulated from other motion than rig_recording."""
    run = runs.load(path)
    if expected is not None and run.frames != expected:
        raise ValueError(f"{run.name} covers {run.frames}, not the requested {expected}")
    arm = armature(scene)
    if missing := [bone for bone in run.bones if bone not in arm.pose.bones]:
        raise ValueError(f"{run.name} moves bones this armature lacks: {', '.join(missing[:3])}")
    if not run.unverified and rig_recording.exists() and not same_motion(
            Path(run.provenance.get("inputs", "")), run.provenance["record"]["inputs"], rig_recording):
        raise ValueError(f"{run.name} was simulated from other motion than this scene shows")
    if run.garment is not None:
        garment_playback.check(scene, run)

    if arm.animation_data and arm.animation_data.action:
        keyed_scenes.clear_keys(arm)  # in an older scene they would override the run
    before = scene.get(ACTIVE, "")
    if before and before != str(run.path):
        scene.xpbd_previous = before
    scene[ACTIVE] = str(run.path)
    scene[RELATIVE] = os.path.relpath(run.path, Path(bpy.data.filepath or run.path).resolve().parent)
    if run.garment is not None:
        garment_playback.build(scene, run)
    else:
        garment_playback.remove(scene)
    overlays.rebuild(scene, run)
    scene.frame_start, scene.frame_end = min(scene.frame_start, run.frames.first), max(scene.frame_end, run.frames.last)
    if preview is not None:
        set_review(scene, preview)
        if not preview.first <= scene.frame_current <= preview.last:
            scene.frame_current = preview.first
    runs.keep_only({str(run.path), scene.xpbd_slot_a, scene.xpbd_slot_b, scene.xpbd_previous})
    scene.frame_set(scene.frame_current)


def forget(scene: bpy.types.Scene) -> None:
    """Play no run. The character rests as without physics."""
    garment_playback.remove(scene)
    overlays.clear()
    for key in (ACTIVE, RELATIVE):
        if key in scene:
            del scene[key]


@bpy.app.handlers.persistent
def on_frame(scene: bpy.types.Scene, _depsgraph: Any = None) -> None:
    """Put everything the run moves on the new frame, before Blender evaluates the scene."""
    run = current(scene)
    if run is None:
        return
    muted = muted_parts(scene)
    bone_playback.apply(armature(scene), run, scene.frame_current, muted)
    garment_playback.apply(scene, run, scene.frame_current, GARMENT_PART in muted)
    overlays.move_guides(run, scene.frame_current)


# ---------------------------------------------------------------------------
# Parts that can be switched off to look at something else. Nothing is simulated again.


def muted_parts(scene: bpy.types.Scene) -> set[str]:
    return set(scene.get(MUTED, []))


def parts(scene: bpy.types.Scene) -> dict[str, bool]:
    """Parts the source moves, and whether each is muted."""
    run = current(scene)
    if run is not None:
        present = [p for p in ("skirt", "panel", "tie", "hair") if p in run.groups] + ([GARMENT_PART] if run.garment is not None else [])
        return {part: part in muted_parts(scene) for part in present}
    if scene.get(SOURCE) == "keyed":
        states = {part: keyed_scenes.muted(armature(scene), part) for part in keyed_scenes.GROUPS}
        return {part: state for part, state in states.items() if state is not None}
    if scene.get(SOURCE) == "bullet":
        tracks = bullet_tracks(scene)
        return {"bullet": tracks[0].mute} if tracks else {}
    return {}


def mute(scene: bpy.types.Scene, part: str, state: bool) -> None:
    """Show a part as it would be without physics. The run and its other parts are unchanged."""
    if current(scene) is not None:
        scene[MUTED] = sorted(muted_parts(scene) | {part} if state else muted_parts(scene) - {part})
    elif part == "bullet":
        for track in bullet_tracks(scene):
            track.mute = state
    else:
        keyed_scenes.mute(armature(scene), part, state)
    scene.frame_set(scene.frame_current)


def bullet_tracks(scene: bpy.types.Scene) -> list[bpy.types.Constraint]:
    """Constraints that make bones follow Bullet's rigid bodies."""
    return [bone.constraints["mmd_tools_rigid_track"] for bone in armature(scene).pose.bones if "mmd_tools_rigid_track" in bone.constraints]
