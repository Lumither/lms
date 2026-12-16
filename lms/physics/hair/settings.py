"""The twin tails: a bundle of strands that share links, in one of three models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from lms.configuration import Configuration, setting


@dataclass(frozen=True, kw_only=True)
class _AnyHair(Configuration):
    drag: float = setting(1.5, "hair_drag", "hair.drag", "Air drag: velocity decay rate", "1/s", 0, 100)
    volume_compliance: float = setting(0.02, "hair_volume", "hair.volume_compliance", "Compliance of the links between neighbouring strands",
                                       "m/N", 0, 10, scale=1000, shown_unit="mm/N")
    volume_stride: int = setting(3, "hair_volume_stride", "hair.volume_stride", "Link every n-th strand node (1 = bundle)", "", 1, 16,
                                 rebuilds_guides=True)
    tail: Literal["pmx", "straight"] = setting("pmx", "hair_tail", "hair.tail", "Leaf tails: PMX bone tail (folds) or straight continuation",
                                               choices=("pmx", "straight"), rebuilds_guides=True, advanced=True)
    resolution: float = setting(0.0, "hair_resolution", "hair.resolution",
                                "0: simulate on the PMX joints; else segments per authored segment", "", 0, 8, rebuilds_guides=True, advanced=True)
    self_collision: Literal["strands", "sides", "off"] = setting(
        "strands", "hair_self", "hair.self_collision", "Hair segment pairs: any two strands, left against right, or none",
        choices=("strands", "sides", "off"), rebuilds_guides=True, advanced=True)
    body_collision: bool = setting(True, "hair_body", "hair.body_collision", "Collide hair with the character", rebuilds_guides=True, advanced=True)
    cloth_collision: bool = setting(True, "hair_cloth", "hair.cloth_collision", "Collide hair with the lattice skirt and panels",
                                    rebuilds_guides=True, advanced=True, needs=lambda p: p.has_lattice)
    radius_scale: float = setting(1.0, "hair_radius_scale", "hair.contact.radius_scale", "Scale of the PMX hair radius used for capsule contact",
                                  "", 0.1, 5)


@dataclass(frozen=True, kw_only=True)
class _Rods(Configuration):
    density: float = setting(0.09, "rod_density", "hair.rod.density", "Linear density of a strand", "kg/m", 1e-4, 10)
    bend: float = setting(2.0, "rod_bend", "hair.rod.bend", "Bending stiffness EI at the tie", "N·m²", 1e-5, 100)
    bend_tip: float = setting(0.05, "rod_bend_tip", "hair.rod.bend_tip", "Bending stiffness EI at the tips (geometric in between)",
                              "N·m²", 1e-5, 100)
    twist: float = setting(0.75, "rod_twist", "hair.rod.twist", "Twist stiffness as GJ / EI", "", 0.01, 10)
    stretch: float = setting(1e4, "rod_stretch", "hair.rod.stretch", "Axial stiffness EA (practically inextensible)", "N", 1, 1e8, advanced=True)
    angular_drag: float = setting(2.0, "rod_angular_drag", "hair.rod.angular_drag", "Angular velocity decay rate", "1/s", 0, 100, advanced=True)
    inertia_radius: float = setting(0.02, "rod_radius", "hair.rod.inertia_radius", "Radius for the segments' rotational inertia", "m", 1e-4, 0.2,
                                    advanced=True, scale=1000, shown_unit="mm")


@dataclass(frozen=True, kw_only=True)
class TreeHair(_Rods, _AnyHair):
    """Cosserat rods with rigid segments, solved directly on the tree of strands. Recommended."""

    contact_compliance: float = setting(0.0, "hair_contact_compliance", "hair.contact.compliance",
                                        "Contact compliance of the hair bundle near the tie (0 = hard)", "m/N", 0, 1, scale=1000, shown_unit="mm/N")
    compliant_reach: float = setting(1e9, "hair_compliance_reach", "hair.contact.compliance_reach",
                                     "Rest path from the tie within which contact is compliant", "m", 0, 1e9,
                                     needs=lambda p: p.hair.contact_compliance > 0)


@dataclass(frozen=True, kw_only=True)
class RodHair(_Rods, _AnyHair):
    """The same rods, relaxed one constraint at a time (Gauss-Seidel)."""


@dataclass(frozen=True, kw_only=True)
class ShapeHair(_AnyHair):
    """Particles held together by shape matching over windows of several sizes."""

    mass: float = setting(0.004, "hair_mass", "hair.shape.mass", "Mass of one hair particle (shape model)", "kg", 1e-6, 1, advanced=True,
                          scale=1000, shown_unit="g")
    mass_profile: Literal["uniform", "pmx"] = setting("uniform", "hair_mass_profile", "hair.shape.mass_profile",
                                                      "Uniform masses or PMX rigid-body ratios (shape model)", choices=("uniform", "pmx"), advanced=True)
    rate_root: float = setting(60.0, "hair_shape_root", "hair.shape.rate_root", "Shape-matching rate at the tie", "1/s", 0, 1e5, advanced=True)
    rate_tip: float = setting(2.0, "hair_shape_tip", "hair.shape.rate_tip", "Shape-matching rate at the tips", "1/s", 0, 1e5, advanced=True)
    window: int = setting(5, "hair_window", "hair.shape.window", "Particles per shape window", "", 3, 33, rebuilds_guides=True, advanced=True)
    levels: int = setting(3, "hair_levels", "hair.shape.levels", "Window resolutions", "", 1, 3, rebuilds_guides=True, advanced=True)
    profile: float = setting(0.5, "hair_profile", "hair.shape.profile", "Depth exponent of the stiffness falloff", "", 0.01, 10, advanced=True)
    bend_compliance: float = setting(-1.0, "hair_bend", "hair.shape.bend_compliance", "i to i+2 distance bending; negative disables", "m/N", -1, 10,
                                     rebuilds_guides=True, advanced=True)


Hair = TreeHair | RodHair | ShapeHair
