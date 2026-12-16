"""Tested starting points. Each call returns the same immutable value; derive variants with `replace`.

    base = mesh_cloth()
    finer = base.replace(garment=base.garment.replace(skirt_levels=1))
"""

from __future__ import annotations

from collections.abc import Callable

from lms.physics.cloth import LatticeSkirt, MeshGarment, Panels
from lms.physics.composition import GarmentT, Physics, PlaceOnFirstPose, RampFromBindPose, Solver, Start
from lms.physics.contact import Capsules, FittedCapsules, GridSDF, NeuralSDF, PmxCapsules
from lms.physics.hair import TreeHair
from lms.physics.tie import ClothTie, RodTie


def _character(garment: GarmentT, start: Start) -> Physics[GarmentT]:
    """Hair bundle, rod tie and fitted capsules, which every preset since M07 shares."""
    return Physics(
        garment=garment,
        tie=RodTie(rows=9),
        hair=TreeHair(drag=5.0, volume_stride=1, tail="straight", radius_scale=1.3, contact_compliance=0.001, compliant_reach=0.6),
        contact=FittedCapsules(percentile=75.0, sleeves=True, masks_cloth=True, masks_hair=True),
        solver=Solver(start=start, compensation=12),
    )


def bone_lattice() -> Physics[LatticeSkirt]:
    """The recommended reference: fast, repeatable, with stiff pleats."""
    return _character(LatticeSkirt(), PlaceOnFirstPose())


def loose_rings() -> Physics[LatticeSkirt]:
    """Ten times the compliance around both layers. Experimental: less hem motion, more separation between the layers."""
    return _character(LatticeSkirt(ring_compliance=0.003, panels=Panels(ring_compliance=0.003)), RampFromBindPose())


def soft() -> Physics[LatticeSkirt]:
    """Softer skirt, panels and tie, with more secondary motion."""
    calm = _character(LatticeSkirt(shape=60.0, panels=Panels(shape=12.0)), RampFromBindPose())
    return calm.replace(tie=RodTie(rows=9, bend=0.09, bend_tip=0.012))


def mesh_cloth() -> Physics[MeshGarment]:
    """Skirt and overlay as triangle-mesh cloth against the exact body surface."""
    return _character(MeshGarment(skirt_levels=0, substeps=192), RampFromBindPose())


def mesh_cloth_against(contact: Capsules | GridSDF | NeuralSDF) -> Physics[MeshGarment]:
    """mesh_cloth with another body for the garment, and nothing else changed."""
    base = mesh_cloth()
    return base.replace(garment=base.garment.replace(body_contact=contact))


def fine_mesh_cloth() -> Physics[MeshGarment]:
    """One subdivision of the skirt and twice the substeps. Unstable over long windows."""
    return _character(MeshGarment(skirt_levels=1, substeps=384), RampFromBindPose())


def first_bundle() -> Physics[LatticeSkirt]:
    """The M05 reference: PMX capsules, hard hair contact and a cloth tie."""
    return Physics(
        garment=LatticeSkirt(),
        tie=ClothTie(),
        hair=TreeHair(drag=5.0, volume_stride=1, tail="straight"),
        contact=PmxCapsules(masks_cloth=True, masks_hair=True),
        solver=Solver(start=PlaceOnFirstPose(), compensation=12),
    )


# Names for the command line, Blender and stored references. The m-names are those of old reports and runs.
BUILT_IN: dict[str, Callable[[], Physics]] = {
    "bone-lattice": bone_lattice,
    "mesh-cloth": mesh_cloth,
    "soft": soft,
    "loose-rings": loose_rings,
    "m05-bundle": first_bundle,
    "m07-fitted": bone_lattice,
    "m08-mesh": mesh_cloth,
    "m08-capsules": lambda: mesh_cloth_against(Capsules()),
    "m08-grid": lambda: mesh_cloth_against(GridSDF()),
    "m08-neural": lambda: mesh_cloth_against(NeuralSDF()),
    "m08-quality": fine_mesh_cloth,
}
