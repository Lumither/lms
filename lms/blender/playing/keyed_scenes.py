"""Simulated motion that is keyed on the armature itself, as in older scenes."""

from __future__ import annotations

from typing import Any

import bpy

GROUPS = {"skirt": "XPBD Skirt", "panel": "XPBD Panel", "tie": "XPBD Tie", "hair": "XPBD Hair"}  # F-curve groups


def channelbag(arm: bpy.types.Object) -> Any:
    from bpy_extras import anim_utils

    ad = arm.animation_data
    return anim_utils.action_get_channelbag_for_slot(ad.action, ad.action_slot)


def clear_keys(arm: bpy.types.Object) -> int:
    bag = channelbag(arm)
    gone = [fc for fc in bag.fcurves if fc.group and fc.group.name in GROUPS.values()]
    for fc in gone:
        bag.fcurves.remove(fc)
    return len(gone)


def mute(arm: bpy.types.Object, group: str, muted: bool) -> None:
    for fc in channelbag(arm).fcurves:
        if fc.group and fc.group.name == GROUPS[group]:
            fc.mute = muted


def muted(arm: bpy.types.Object, group: str) -> bool | None:
    states = [fc.mute for fc in channelbag(arm).fcurves if fc.group and fc.group.name == GROUPS[group]]
    return states[0] if states else None
