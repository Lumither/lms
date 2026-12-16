"""The skirt with its transparent overlay: a lattice of bones, or the model's own triangles as cloth."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lms.configuration import Choice, Configuration, choice, group, required, setting
from lms.physics.contact import BodyContact, Capsules, GridSDF, NeuralSDF, SkinnedMesh


@dataclass(frozen=True, kw_only=True)
class Panels(Configuration):
    """The transparent outer panels of the lattice skirt."""

    mass: float = setting(0.0008, "panel_mass", "panels.mass", "Mass of one panel particle", "kg", 1e-6, 1, scale=1000, shown_unit="g")
    shape: float = setting(120.0, "panel_shape", "panels.shape", "Shape-matching rate of the 3x3 patches", "1/s", 0, 1e5)
    column_compliance: float = setting(1e-7, "panel_column", "panels.column_compliance", "Compliance along the columns", "m/N", 0, 1,
                                       scale=1e6, shown_unit="µm/N")
    ring_compliance: float = setting(3e-4, "panel_ring", "panels.ring_compliance", "Compliance around the panels", "m/N", 0, 1,
                                     scale=1e6, shown_unit="µm/N")
    shear_compliance: float = setting(3e-4, "panel_shear", "panels.shear_compliance", "Compliance of the diagonals", "m/N", 0, 1,
                                      scale=1e6, shown_unit="µm/N")
    drag: float = setting(4.0, "panel_drag", "panels.drag", "Air drag: velocity decay rate", "1/s", 0, 100)
    radius: float = setting(0.012, "panel_radius", "panels.radius", "Collision radius of panel segments", "m", 0, 0.1, scale=1000, shown_unit="mm")
    gap: float = setting(0.0, "panel_gap", "panels.gap", "Minimum radial distance of the panels outside the skirt", "m", 0, 0.2,
                         scale=1000, shown_unit="mm")


@dataclass(frozen=True, kw_only=True)
class LatticeSkirt(Configuration):
    """Particles on the skirt's bones, which then carry the rendered mesh. Fast and repeatable."""

    mass: float = setting(0.0025, "skirt_mass", "skirt.mass", "Mass of one skirt particle", "kg", 1e-6, 1, scale=1000, shown_unit="g")
    shape: float = setting(400.0, "skirt_shape", "skirt.shape", "Shape-matching rate of the 3x3 patches (higher is stiffer)", "1/s", 0, 1e5)
    column_compliance: float = setting(1e-7, "skirt_column", "skirt.column_compliance", "Compliance along the columns (waist to hem)", "m/N", 0, 1,
                                       scale=1e6, shown_unit="µm/N")
    ring_compliance: float = setting(3e-4, "skirt_ring", "skirt.ring_compliance", "Compliance around the skirt (circumferential)", "m/N", 0, 1,
                                     scale=1e6, shown_unit="µm/N")
    shear_compliance: float = setting(3e-4, "skirt_shear", "skirt.shear_compliance", "Compliance of the diagonals (shear)", "m/N", 0, 1,
                                      scale=1e6, shown_unit="µm/N")
    drag: float = setting(2.0, "skirt_drag", "skirt.drag", "Air drag: velocity decay rate", "1/s", 0, 100)
    radius: float = setting(0.012, "skirt_radius", "skirt.radius", "Collision radius of skirt segments (capsule contact and layer pairs)",
                            "m", 0, 0.1, scale=1000, shown_unit="mm")
    end_markers: bool = setting(True, "skirt_end_markers", "skirt.end_markers",
                                "Build the last ring from the PMX row-6 end markers' tails, which fold back 90 mm", rebuilds_guides=True, advanced=True)
    panels: Panels | None = choice(Panels(), Choice("", "", "", {"": Panels}, "", ("panels", "panels.enabled", "Simulate the transparent outer panels")))


@dataclass(frozen=True, kw_only=True)
class Fabric(Configuration):
    """One layer of mesh cloth. Every value is needed: there is no general fabric."""

    density: float = required("garment_{part}_density", "garment.{part}.density", "Areal density of the {part} fabric", "kg/m²", 1e-3, 5,
                              scale=1000, shown_unit="g/m²")
    warp: float = required("garment_{part}_warp", "garment.{part}.warp", "Membrane stiffness along the warp (down the {part})", "N/m", 1, 1e6)
    weft: float = required("garment_{part}_weft", "garment.{part}.weft", "Membrane stiffness along the weft (around the {part})", "N/m", 1, 1e6)
    shear: float = required("garment_{part}_shear", "garment.{part}.shear", "In-plane shear stiffness (triangle strain membrane only)", "N/m",
                            1, 1e6, advanced=True)
    bend: float = required("garment_{part}_bend", "garment.{part}.bend", "Bending stiffness (discrete shells)", "N·m", 1e-9, 1,
                           scale=1e6, shown_unit="µN·m")
    crease: float = required("garment_{part}_crease", "garment.{part}.crease", "Bending stiffness multiplier on pressed folds (the pleats)",
                             "", 0.01, 1000)
    crease_angle: float = required("garment_{part}_crease_angle", "garment.{part}.crease_angle", "Rest dihedral angle above which an edge is a fold",
                                   "deg", 1, 179, advanced=True)
    damping: float = required("garment_{part}_damping", "garment.{part}.damping", "Internal (stiffness-proportional) damping time constant", "s", 0, 1,
                              scale=1000, shown_unit="ms")
    stretch_limit: float = required("garment_{part}_stretch_limit", "garment.{part}.stretch_limit", "Maximum strain (hard limit; 0 = none)", "", 0, 2,
                                    advanced=True)
    air_drag: float = required("garment_{part}_air", "garment.{part}.air_drag", "Normal drag coefficient Cd against still air", "", 0, 10)
    drag: float = required("garment_{part}_drag", "garment.{part}.drag", "Isotropic velocity damping (numerical safety)", "1/s", 0, 100, advanced=True)


SKIRT_FABRIC = Fabric(density=0.2, warp=2000.0, weft=2000.0, shear=200.0, bend=5e-5, crease=20.0, crease_angle=30.0, damping=0.001,
                      stretch_limit=0.08, air_drag=1.2, drag=0.05)
OVERLAY_FABRIC = Fabric(density=0.08, warp=800.0, weft=800.0, shear=80.0, bend=1e-4, crease=1.0, crease_angle=30.0, damping=0.001,
                        stretch_limit=0.08, air_drag=1.2, drag=0.05)

BODY_CONTACT = Choice("garment_contact", "garment.body_contact",
                      "Body collision representation: the exact skinned surface (signed by winding number), fitted capsules, "
                      "per-bone distance grids, a neural distance field, or none",
                      {"mesh": SkinnedMesh, "capsules": Capsules, "grid": GridSDF, "neural": NeuralSDF}, "mesh", none="none", rebuilds_guides=False)


@dataclass(frozen=True, kw_only=True)
class MeshGarment(Configuration):
    """The PMX skirt and overlay as triangle-mesh cloth.
    Sensitive to rounding: compare variants over several starts."""

    skirt_levels: int = setting(1, "garment_skirt_levels", "garment.skirt_levels", "Midpoint subdivisions of the skirt simulation sheet", "", 0, 3,
                                rebuilds_guides=True)
    overlay_levels: int = setting(0, "garment_overlay_levels", "garment.overlay_levels", "Midpoint subdivisions of the overlay simulation sheet",
                                  "", 0, 3, rebuilds_guides=True)
    waistband: bool = setting(True, "garment_waistband", "garment.waistband", "Pin the waistband (row-0 skirt bones) as well as the seam",
                              rebuilds_guides=True, advanced=True)
    body_contact: BodyContact | None = choice(SkinnedMesh(), BODY_CONTACT)
    substeps: int = setting(64, "garment_substeps", "garment.substeps", "Garment substeps per frame", "", 1, 1024)
    iterations: int = setting(1, "garment_iterations", "garment.iterations", "Constraint sweeps per substep", "", 1, 50, advanced=True)
    body_thickness: float = setting(0.003, "garment_thickness", "garment.body_thickness", "Distance the garment keeps from the body surface", "m",
                                    0, 0.05, scale=1000, shown_unit="mm")
    body_friction: float = setting(0.4, "garment_friction", "garment.body_friction", "Coulomb friction against the body", "", 0, 2)
    cloth_contact: Literal["off", "layers", "all"] = setting(
        "layers", "garment_cloth_contact", "garment.cloth_contact",
        "Cloth-cloth contact: off, between skirt and overlay, or also within a layer (folds)", choices=("off", "layers", "all"))
    cloth_thickness: float = setting(0.002, "garment_cloth_thickness", "garment.cloth_thickness", "Distance kept between cloth surfaces", "m", 0, 0.02,
                                     scale=1000, shown_unit="mm")
    air_density: float = setting(1.2, "garment_air_density", "garment.air_density", "Density of the still air for normal drag", "kg/m³", 0, 5,
                                 advanced=True)
    skirt: Fabric = group(SKIRT_FABRIC, "skirt")
    overlay: Fabric = group(OVERLAY_FABRIC, "overlay")


Garment = LatticeSkirt | MeshGarment
