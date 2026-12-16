"""Builds the scenes playback opens: motion without physics, the Bullet reference, and the player for baked runs.

    scenes motion OUT.blend --clip JSON [--pivots aligned|stock]
    scenes player OUT.blend --clip ...
    scenes rig OUT.npz --clip ...

The player and the rig recording are staged at frame 0 in the same way,
so any run simulated from the recording fits the player's armature.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import bpy

from lms.assets import Character, Motion, Pivots, from_json
from lms.blender.building import mmd, read_rig
from lms.blender.building.staging import ROOT_SCALE, center_on_stage, remember_textures
from lms.blender.playing import scene_store
from lms.frames import Frames
from lms.interop.rig_snapshot import RigSnapshot
from lms.motion.character import CHEST, HEAD, HIPS, SIMULATED
from lms.physics.presets import bone_lattice


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="scenes")
    parser.add_argument("kind", choices=("motion", "player", "rig"))
    parser.add_argument("out", type=Path)
    add_clip_arguments(parser)
    args = parser.parse_args(arguments)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    character, motion = chosen_clip(args)
    if args.kind == "motion":
        load_motion(character, motion, mmd.IMPORT_TYPES)
        bpy.context.scene.frame_set(0)
    else:
        rig = staged_scene(character, motion)
        if args.kind == "rig":
            record_rig(args.out, rig)
            return 0
    remember_textures()
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()))
    print(f"saved     {args.out} ({args.out.stat().st_size / 1e6:.1f} MB)")
    return 0


def add_clip_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--clip", required=True, metavar="JSON", help="a character and a motion, from lms.assets.to_json")
    parser.add_argument("--pivots", choices=tuple(Pivots), help="torso pivots, instead of the motion's own choice")


def chosen_clip(args: argparse.Namespace) -> tuple[Character, Motion]:
    """The character and the motion, with the pivots to use here."""
    character, motion = from_json(args.clip)
    return character, replace(motion, pivots=Pivots(args.pivots or motion.pivots))


def load_motion(character: Character, motion: Motion, types: set[str]) -> tuple[bpy.types.Object, bpy.types.Object, Frames]:
    """Import the character performing the motion, unstaged and without simulated physics: root, armature, frames."""
    mmd.enable_mmd_tools()
    root, arm, _ = mmd.import_pmx(character.path, types)
    if motion.pivots is Pivots.ALIGNED:
        mmd.align_pivots(arm)
    frames = Frames(*mmd.apply_vmd(root, arm, motion.path))
    scene_store.store_clip(bpy.context.scene, character, motion, frames)
    return root, arm, frames


def staged_scene(character: Character, motion: Motion) -> RigSnapshot:
    """The character on the stage at frame 0 with nothing simulated:
    no rigid bodies, and a second set of skirt bones so the outer panels can move on their own."""
    mmd.enable_mmd_tools()
    root, arm, meshes = mmd.import_pmx(character.path, mmd.IMPORT_TYPES | {"PHYSICS"})
    scene = bpy.context.scene
    rigid = read_rig.read_rigid_bodies(scene, arm)
    removed = read_rig.remove_rigid(scene, lambda name: True)
    moved = read_rig.duplicate_panel_bones(arm, meshes[0])
    print(f"rig       {removed} rigid bodies removed, {len(rigid.colliders)} colliders kept, {moved} outer-panel weights moved")
    if motion.pivots is Pivots.ALIGNED:
        mmd.align_pivots(arm)
    first, last = mmd.apply_vmd(root, arm, motion.path)
    scene_store.store_clip(scene, character, motion, Frames(first, last))
    root.scale = (ROOT_SCALE,) * 3
    center_on_stage(scene, root, first)
    bpy.context.view_layer.update()  # the snapshot reads arm.matrix_world
    scene.frame_start, scene.frame_end = first, last
    scene.use_preview_range = True
    scene.frame_preview_start, scene.frame_preview_end = first, last
    rig = read_rig.rig_snapshot(arm, meshes[0], rigid)
    scene_store.store(scene, bone_lattice(), (first, last), rig.colliders)
    scene.frame_set(first)
    return rig


def record_rig(path: Path, rig: RigSnapshot) -> None:
    """Every frame's motion of the bones any configuration reads, with the rig at rest."""
    scene = bpy.context.scene
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    bones = followed_bones(rig)
    frames = list(range(scene.frame_start, scene.frame_end + 1))
    rig.write(path, bones, read_rig.record_poses(scene, arm, bones, frames), frames)
    print(f"recorded  {len(frames)} frames of {len(bones)} bones -> {path} ({path.stat().st_size / 1e6:.1f} MB)")


def followed_bones(rig: RigSnapshot) -> list[str]:
    """Bones the simulation reads: those guides and colliders follow, and those simulated chains hang from."""
    simulated = [name_j.startswith(SIMULATED) for name_j in rig.name_j]
    roots = {rig.names[p] for p, inside in zip(rig.parent, simulated) if inside and p >= 0 and not simulated[p]}
    by_name_j = dict(zip(rig.name_j, rig.names))
    return sorted(roots | {c["bone"] for c in rig.colliders} | {by_name_j[b] for b in (HIPS, CHEST, HEAD)})
