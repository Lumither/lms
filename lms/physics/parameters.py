"""Physics as the flat record that solvers read and runs store.

Names, defaults and limits come from the typed classes by way of schema.py. Nothing here may define them a second time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from lms.physics.composition import SCHEMA, Physics


@dataclass(frozen=True)
class Params:
    """One value per setting, in SI units. Built by `flatten`."""

    cloth: bool
    tie: bool
    hair: bool
    gravity: float
    substeps: int
    iterations: int
    settle: int
    init: str
    init_frames: int
    init_reference: str
    cloth_model: str
    garment_skirt_levels: int
    garment_overlay_levels: int
    garment_waistband: bool
    garment_contact: str
    garment_substeps: int
    garment_iterations: int
    garment_thickness: float
    garment_friction: float
    garment_cloth_contact: str
    garment_cloth_thickness: float
    garment_air_density: float
    garment_skirt_density: float
    garment_skirt_warp: float
    garment_skirt_weft: float
    garment_skirt_shear: float
    garment_skirt_bend: float
    garment_skirt_crease: float
    garment_skirt_crease_angle: float
    garment_skirt_damping: float
    garment_skirt_stretch_limit: float
    garment_skirt_air: float
    garment_skirt_drag: float
    garment_overlay_density: float
    garment_overlay_warp: float
    garment_overlay_weft: float
    garment_overlay_shear: float
    garment_overlay_bend: float
    garment_overlay_crease: float
    garment_overlay_crease_angle: float
    garment_overlay_damping: float
    garment_overlay_stretch_limit: float
    garment_overlay_air: float
    garment_overlay_drag: float
    compensate: int
    compensate_relax: float
    friction: float
    margin: float
    embedded: float
    stretch: float
    frame_rate: float
    panels: bool
    skirt_mass: float
    skirt_column: float
    skirt_ring: float
    skirt_shear: float
    skirt_shape: float
    skirt_drag: float
    skirt_radius: float
    skirt_end_markers: bool
    panel_mass: float
    panel_column: float
    panel_ring: float
    panel_shear: float
    panel_shape: float
    panel_drag: float
    panel_radius: float
    panel_gap: float
    tie_mass: float
    tie_shape: float
    tie_drag: float
    contact: str
    surface_inner: bool
    contact_fit: float
    contact_sleeves: bool
    hair_contact_compliance: float
    hair_radius_scale: float
    hair_compliance_reach: float
    hair_thickness: float
    cloth_thickness: float
    tie_radius: float
    tie_model: str
    tie_density: float
    tie_bend: float
    tie_bend_tip: float
    tie_twist: float
    tie_stretch: float
    tie_angular_drag: float
    tie_inertia_radius: float
    tie_chest: bool
    tie_rows: int
    hair_mass: float
    hair_shape_root: float
    hair_shape_tip: float
    hair_window: int
    hair_profile: float
    hair_drag: float
    hair_volume: float
    hair_volume_stride: int
    hair_levels: int
    hair_bend: float
    hair_mass_profile: str
    hair_self: str
    hair_body: bool
    hair_cloth: bool
    hair_pmx_masks: bool
    cloth_pmx_masks: bool
    hair_model: str
    rod_density: float
    rod_radius: float
    rod_bend: float
    rod_bend_tip: float
    rod_twist: float
    rod_stretch: float
    rod_angular_drag: float
    hair_resolution: float
    hair_tail: str
    rod_compensate_relax: float


if _unmatched := SCHEMA.defaults.keys() ^ Params.__annotations__.keys():
    raise TypeError(f"Params and the settings classes disagree about {', '.join(sorted(_unmatched))}")


def flatten(physics: Physics) -> Params:
    """The solvers' view of a configuration."""
    return Params(**SCHEMA.to_record(physics))


def from_stored(record: Mapping[str, Any]) -> Physics:
    """Read the settings of any run, including ones from earlier versions. Raises ConfigError if they are not understood."""
    values = dict(record)
    values.setdefault("init", "place")  # runs without this setting started rigidly on the first pose
    for old, names in SCHEMA.old_names.items():
        if old in values:
            value = values.pop(old)
            for name in names:
                values.setdefault(name, value)
    if "skirt_ring" in values:
        # One value once set ring and shear of both layers, and columns used `stretch`.
        for name in ("skirt_shear", "panel_ring", "panel_shear"):
            values.setdefault(name, values["skirt_ring"])
        for name in ("skirt_column", "panel_column"):
            values.setdefault(name, values.get("stretch", SCHEMA.defaults["stretch"]))
    return SCHEMA.from_record(values)
