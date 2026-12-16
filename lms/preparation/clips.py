"""Builds the recordings and scenes of a clip in a headless Blender, or finds the ones already there."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from lms.assets import Character, Motion, Pivots, to_json
from lms.frames import Frames
from lms.preparation import materials
from lms.preparation.clip_files import ClipFile, ClipFiles
from lms.preparation.mmd_tools import install_mmd_tools
from lms.workspace import blender_process
from lms.workspace.files import pending, publish_text

Log = Callable[[str], None]


def prepare_clip(character: Character, motion: Motion, log: Log = print) -> None:
    """Build the character's materials, the player and both recordings unless they exist for the current inputs.

    Raises FileNotFoundError for missing assets and RuntimeError if Blender fails.
    Earlier files stay as they are in every case."""
    clip = ClipFiles(character, motion)
    rig(clip, log)
    surface(clip, log)
    materials.prepare(character, log)


def rig(clip: ClipFiles, log: Log = print) -> Path:
    return _ensure(clip.rig, lambda out: ["building.scenes", "rig", str(out), "--clip", _described(clip)], log)


def player(clip: ClipFiles, log: Log = print) -> Path:
    return _ensure(clip.player, lambda out: ["building.scenes", "player", str(out), "--clip", _described(clip)], log)


def surface(clip: ClipFiles, log: Log = print) -> Path:
    """The surface is read from the player, so this builds both."""
    scene = player(clip, log)
    return _ensure(clip.surface, lambda out: ["building.record_surface", str(scene), str(out)], log)


def motion_scene(clip: ClipFiles, pivots: Pivots | None, log: Log = print) -> Path:
    """pivots replaces the motion's own choice."""
    file = clip.motion_scene(pivots)
    return _ensure(file, lambda out: ["building.scenes", "motion", str(out), "--clip", _described(clip), "--pivots", file.record["pivots"]], log)


def bullet_scene(clip: ClipFiles, frames: Frames | None, warmup: int, pivots: Pivots | None, log: Log = print) -> Path:
    """Bake rigid bodies over `frames`, or the whole motion for None. The whole motion takes many minutes."""
    file = clip.bullet_scene(frames, warmup, pivots)
    return _ensure(file, lambda out: ["building.bullet", str(out), "--clip", _described(clip), "--pivots", file.record["pivots"],
                                      "--frames", str(frames or "full"), "--warmup", str(warmup)], log)


def _described(clip: ClipFiles) -> str:
    """The clip itself as data: Blender resolves no names."""
    return to_json(clip.character, clip.motion)


def _ensure(file: ClipFile, arguments: Callable[[Path], list[str]], log: Log) -> Path:
    """Return the finished file, building it under a temporary name first if there is none."""
    if file.path.exists():
        log(f"{file.kind:9} reused   {file.path}")
        return file.path
    log(f"{file.kind:9} building ({file.difference()})")
    install_mmd_tools()
    with pending(file.path) as out:
        blender_process.run_logged(blender_process.command(*arguments(out), background=True), file.path.stem)
        if not out.is_file():
            raise RuntimeError(f"Blender wrote no {file.kind}; see {blender_process.LOGS / file.path.stem}.log")
        out.chmod(0o444)  # its name vouches for its content, so Blender must not save over it
        publish_text(file.path.with_suffix(".json"), json.dumps(file.record, indent=1, sort_keys=True, ensure_ascii=False))
    log(f"{file.kind:9} built    {file.path}")
    return file.path
