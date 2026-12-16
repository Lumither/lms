"""Imports the PMX character and VMD motion with MMD Tools."""

from __future__ import annotations

from pathlib import Path

import addon_utils
import bpy

SCALE = 0.08  # metres per PMX unit
IMPORT_TYPES = {"MESH", "ARMATURE", "DISPLAY", "MORPHS"}


def enable_mmd_tools() -> None:
    mod = addon_utils.enable("bl_ext.user_default.mmd_tools", default_set=True)
    if mod is None or not hasattr(bpy.ops.mmd_tools, "import_model"):
        raise RuntimeError("MMD Tools is not installed; run `uv run lms prepare`")
    version = ".".join(map(str, addon_utils.module_bl_info(mod).get("version", ())))
    print(f"MMD Tools {version} from {Path(mod.__file__).parent}")


def import_pmx(pmx: Path, types: set[str] = IMPORT_TYPES) -> tuple[bpy.types.Object, bpy.types.Object, list[bpy.types.Object]]:
    """Replace the scene's objects with the character: its root, armature and meshes."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    result = bpy.ops.mmd_tools.import_model(
        filepath=str(pmx), scale=SCALE, types=types, log_level="WARNING"
    )
    if "FINISHED" not in result:
        raise RuntimeError(f"PMX import failed: {result}")
    root = next(o for o in bpy.data.objects if o.mmd_type == "ROOT")
    arm = next(o for o in root.children_recursive if o.type == "ARMATURE")
    meshes = [o for o in arm.children_recursive if o.type == "MESH" and o.mmd_type == "NONE"]
    return root, arm, meshes


def bone(arm: bpy.types.Object, name_j: str) -> bpy.types.PoseBone:
    """The pose bone with a Japanese PMX name. Raises KeyError."""
    for pb in arm.pose.bones:
        if pb.mmd_bone.name_j == name_j:
            return pb
    raise KeyError(name_j)


def align_pivots(arm: bpy.types.Object) -> None:
    """Move torso pivots onto 下半身, as motions made for another lower body ask. Blender copy only."""
    from bl_ext.user_default.mmd_tools.core.bone import FnBone

    FnBone.clean_additional_transformation(arm)
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    names = {pb.mmd_bone.name_j: pb.name for pb in arm.pose.bones}
    ebones = arm.data.edit_bones
    base = ebones[names["下半身"]].head.copy()
    for name in ("センター", "グルーブ", "腰", "上半身"):
        eb = ebones[names[name]]
        print(f"align     {name}: moved {(base - eb.head).length * 1000:.1f} mm")
        eb.translate(base - eb.head)
    bpy.ops.object.mode_set(mode="OBJECT")
    FnBone.apply_additional_transformation(arm)


def apply_vmd(root: bpy.types.Object, arm: bpy.types.Object, vmd: Path) -> tuple[int, int]:
    """Key the motion so that VMD frame N is scene frame N. Returns the first and last frame."""
    bpy.ops.object.select_all(action="DESELECT")
    root.select_set(True)
    bpy.context.view_layer.objects.active = root
    # MMD Tools keys VMD frame N at frame_current + N.
    bpy.context.scene.frame_set(0)
    result = bpy.ops.mmd_tools.import_vmd(
        filepath=str(vmd.resolve()), scale=SCALE, bone_mapper="PMX",
        update_scene_settings=True, log_level="WARNING",
    )
    if "FINISHED" not in result:
        raise RuntimeError(f"VMD import failed: {result}")
    # Without property drivers, keyed IK states only apply at import.
    root.mmd_root.use_property_driver = True
    # MMD Tools leaves these drivers flagged invalid in Blender 5.2; re-assigning clears the flag.
    drivers = [d for o in (arm, *arm.children_recursive) if o.animation_data for d in o.animation_data.drivers]
    for d in drivers:
        d.driver.expression = d.driver.expression
    scene = bpy.context.scene
    scene.frame_set(1)
    invalid = [d.data_path for d in drivers if not d.driver.is_valid]
    print(f"drivers   {len(drivers)} on armature and meshes, invalid {len(invalid)}")
    if invalid:
        raise RuntimeError(f"invalid drivers: {invalid[:5]}")
    print(f"VMD       {vmd.name} frames {scene.frame_start}-{scene.frame_end} at {scene.render.fps} fps")
    for obj in [arm, *(o.data.shape_keys for o in arm.children_recursive if o.type == "MESH" and o.data.shape_keys)]:
        ad = obj.animation_data
        act, slot = (ad.action, ad.action_slot) if ad else (None, None)
        curves = sum(len(cb.fcurves) for layer in act.layers for strip in layer.strips
                     for cb in strip.channelbags) if act else 0
        print(f"action    {obj.name}: {act.name if act else None} slot={slot.identifier if slot else None} "
              f"fcurves={curves}")
        if obj != arm and act is None and not _has_morph_keys(vmd):
            continue  # MMD Tools creates no shape-key action for a bone-only VMD.
        if act is None or slot is None:
            raise RuntimeError(f"no bound action on {obj.name}")
    return scene.frame_start, scene.frame_end


def _has_morph_keys(path: Path) -> bool:
    """Check the source only if a facial action is missing after import."""
    from bl_ext.user_default.mmd_tools.core.vmd import File

    motion = File()
    motion.load(filepath=str(path))
    return bool(motion.shapeKeyAnimation)


def character(scene: bpy.types.Scene) -> tuple[bpy.types.Object, bpy.types.Object]:
    """The armature and the body mesh, which is the one with all PMX materials."""
    return (next(o for o in scene.objects if o.type == "ARMATURE"),
            next(o for o in scene.objects if o.type == "MESH" and len(o.material_slots) == 31))
