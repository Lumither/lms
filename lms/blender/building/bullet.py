"""The reference: MMD Tools rigid-body physics, baked by Bullet.

    bullet OUT.blend --clip JSON --frames full|FIRST-LAST [--warmup 60] [--pivots ...] [--stock-physics]

The scene is scaled and centred before the build, so Bullet simulates in the space Luminous renders.
Do not move or rescale the root afterwards.
Results depend on the simulated history, iterations and substeps; they are not ground truth.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import bpy
import numpy as np
import numpy.typing as npt

from lms.blender.building import mmd
from lms.blender.building.scenes import add_clip_arguments, chosen_clip, load_motion
from lms.blender.building.staging import ROOT_SCALE, center_on_stage, remember_textures
from lms.frames import Frames

# MMD's Bullet world uses 9.8 x 10 units/s^2 (three.js MMDPhysics, babylon-mmd).
MMD_GRAVITY = 98.0
# MMD Tools only honours PMX collision masks for pairs closer than this many radii. Large values honour all of them.
MASK_DISTANCE, STOCK_MASK_DISTANCE = 1000.0, 1.5


def main(arguments: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="bullet")
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", required=True, help="full, a window named by the motion, or FIRST-LAST")
    parser.add_argument("--warmup", type=int, default=60, help="frames simulated before the first shown one; ignored for full")
    add_clip_arguments(parser)
    parser.add_argument("--stock-physics", action="store_true", help="MMD Tools' own gravity and collision mask handling")
    args = parser.parse_args(arguments)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    character, motion = chosen_clip(args)
    root, _, whole_motion = load_motion(character, motion, mmd.IMPORT_TYPES | {"PHYSICS"})
    remember_textures()
    scene = bpy.context.scene
    whole = args.frames == "full"
    shown = whole_motion if whole else motion.frames(args.frames)
    root.scale = (ROOT_SCALE,) * 3
    center_on_stage(scene, root, shown.first)
    bake_bullet(scene, root, shown.first if whole else shown.first - args.warmup, shown,
                gravity=9.81 if args.stock_physics else MMD_GRAVITY * mmd.SCALE * ROOT_SCALE,
                mask_distance=STOCK_MASK_DISTANCE if args.stock_physics else MASK_DISTANCE)
    if whole:
        save_verified(scene, args.out, shown)
        return 0
    scene.frame_set(shown.first)
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out.resolve()))
    print(f"saved     {args.out}")
    return 0


def physics_bones(arm: bpy.types.Object) -> list[bpy.types.PoseBone]:
    """Bones that follow a rigid body."""
    return [pb for pb in arm.pose.bones if "mmd_tools_rigid_track" in pb.constraints]


def bake_bullet(scene: bpy.types.Scene, root: bpy.types.Object, first: int, shown: Frames, *, gravity: float, mask_distance: float,
                substeps: int | None = None, iterations: int | None = None) -> None:
    """Build MMD Tools physics on the first simulated frame and bake the point cache through shown.last.
    gravity is in m/s^2 of the staged scene; substeps and iterations override MMD Tools' 6 and 10."""
    scene.gravity = (0.0, 0.0, -gravity)
    bpy.ops.mmd_tools.rigid_body_world_update()
    world = scene.rigidbody_world
    if substeps:
        world.substeps_per_frame = substeps
    if iterations:
        world.solver_iterations = iterations
    print(f"world     gravity {scene.gravity[2]:.3f} m/s², {scene.render.fps} fps, "
          f"{world.substeps_per_frame} substeps, {world.solver_iterations} iterations")

    # MMD Tools poses dynamic bodies from the current frame, so build on the first simulated frame.
    scene.frame_set(first)
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = root
    root.select_set(True)
    t = time.perf_counter()
    if "FINISHED" not in bpy.ops.mmd_tools.build_rig(non_collision_distance_scale=mask_distance):
        raise RuntimeError("build_rig failed")
    print(f"build     frame {first}, non-collision distance scale {mask_distance}, {time.perf_counter() - t:.1f} s")
    world.enabled = True
    last = shown.last
    world.point_cache.frame_start, world.point_cache.frame_end = first, last
    scene.frame_start, scene.frame_end = first, last
    scene.use_preview_range = True
    scene.frame_preview_start, scene.frame_preview_end = shown.first, last
    print(f"baking    {first}–{last} ({last - first + 1} frames)", flush=True)
    t = time.perf_counter()
    scene.frame_set(first)
    with bpy.context.temp_override(scene=scene, point_cache=world.point_cache):
        if "FINISHED" not in bpy.ops.ptcache.bake(bake=True):
            raise RuntimeError("bake failed")
    if not world.point_cache.is_baked or (world.point_cache.frame_start, world.point_cache.frame_end) != (first, last):
        raise RuntimeError("Incomplete rigid body cache")
    print(f"bake      frames {first}-{last} ({last - first + 1}), warm-up {shown.first - first}, "
          f"{time.perf_counter() - t:.1f} s, baked={world.point_cache.is_baked}")


def sample_heads(scene: bpy.types.Scene, frame: int) -> npt.NDArray[np.float64]:
    scene.frame_set(frame)
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    heads = np.array([arm.matrix_world @ pb.head for pb in physics_bones(arm)], dtype=np.float64)
    if not heads.size or not np.isfinite(heads).all():
        raise RuntimeError(f"Invalid physics pose at frame {frame}")
    return heads


def save_verified(scene: bpy.types.Scene, path: Path, shown: Frames) -> None:
    """Save, reopen and compare three poses before the scene appears under its name."""
    first, last = shown.first, shown.last
    scene["m03_full_range"] = [first, last]
    scene.lock_frame_selection_to_range = True
    samples = {frame: sample_heads(scene, frame) for frame in (first, (first + last) // 2, last)}
    scene.frame_set(first)
    path = path.resolve()
    # Keep the same directory for relative texture paths. Publish only after replay.
    pending = path.with_suffix(".pending.blend")
    if "FINISHED" not in bpy.ops.wm.save_as_mainfile(filepath=str(pending)):
        raise RuntimeError(f"Could not save {pending}")
    if "FINISHED" not in bpy.ops.wm.open_mainfile(filepath=str(pending)):
        raise RuntimeError(f"Could not reopen {pending}")
    scene = bpy.context.scene
    world = scene.rigidbody_world
    if not world or not world.enabled or not world.point_cache.is_baked:
        raise RuntimeError("Reopened scene has no active bake")
    cache = world.point_cache
    if (cache.frame_start, cache.frame_end) != (first, last) or not scene.use_preview_range or (
        scene.frame_preview_start, scene.frame_preview_end
    ) != (first, last):
        raise RuntimeError("Reopened cache or preview range differs from the clip")
    for frame in reversed(samples):
        actual = sample_heads(scene, frame)
        if actual.shape != samples[frame].shape or not np.allclose(actual, samples[frame], atol=1e-5, rtol=0):
            raise RuntimeError(f"Reopened physics pose differs at frame {frame}")
    pending.replace(path)
    print(f"saved     {path}, verified replay at {list(samples)}, {len(samples[first])} tracked bones")
