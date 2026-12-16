"""What a scene remembers about its clip and the simulation it shows, as JSON in custom properties."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import bpy

from lms.assets import Character, Motion, PatchworkStaccato, YYB10th, from_json, to_json
from lms.frames import Frames
from lms.physics import Physics
from lms.physics.composition import SCHEMA
from lms.workspace import legacy

KEY = "xpbd"
CLIP_KEY = "lms_clip"


@dataclass(frozen=True)
class SceneClip:
    """Whose performance the scene holds, and the frames of the whole motion."""

    character: Character
    motion: Motion
    frames: Frames


def store_clip(scene: bpy.types.Scene, character: Character, motion: Motion, frames: Frames) -> None:
    scene[CLIP_KEY] = json.dumps(dict(clip=to_json(character, motion), first=frames.first, last=frames.last))


def clip(scene: bpy.types.Scene) -> SceneClip:
    """The clip the scene shows. Scenes that predate the note all show the same one."""
    noted = json.loads(scene[CLIP_KEY]) if CLIP_KEY in scene else {}
    if "clip" not in noted:
        return SceneClip(YYB10th, PatchworkStaccato, legacy.SCENE_FRAMES)
    return SceneClip(*from_json(noted["clip"]), Frames(noted["first"], noted["last"]))


def store(scene: bpy.types.Scene, physics: Physics, window: tuple[int, int], colliders: Sequence[dict[str, Any]]) -> None:
    """window is the first and last simulated frame, warm-up included."""
    scene[KEY] = json.dumps(dict(params=SCHEMA.to_record(physics), window=window, first=window[0], colliders=list(colliders)))


def stored(scene: bpy.types.Scene) -> dict[str, Any] | None:
    return json.loads(scene[KEY]) if KEY in scene else None
