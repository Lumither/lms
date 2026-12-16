"""The tie, as a rod or as three columns of cloth."""

from __future__ import annotations

from dataclasses import dataclass

from lms.configuration import Configuration, setting


@dataclass(frozen=True, kw_only=True)
class _AnyTie(Configuration):
    rows: int = setting(10, "tie_rows", "tie.rows", "Guide rows: 9 ends at D9's head; 10 adds D9's end-marker tail (folds back)", "", 9, 10,
                        rebuilds_guides=True, advanced=True)
    radius: float = setting(0.004, "tie_radius", "tie.radius", "Collision radius of the tie (capsule and surface contact)", "m", 0, 0.1,
                            scale=1000, shown_unit="mm")
    drag: float = setting(2.5, "tie_drag", "tie.drag", "Air drag: velocity decay rate", "1/s", 0, 100)


@dataclass(frozen=True, kw_only=True)
class RodTie(_AnyTie):
    """One Cosserat rod in the direct tree solver. Recommended; cannot be combined with RodHair."""

    density: float = setting(0.15, "tie_density", "tie.density", "Linear density of the rod tie", "kg/m", 1e-4, 10)
    bend: float = setting(0.2, "tie_bend", "tie.bend", "Bending stiffness EI at the knot", "N·m²", 1e-5, 100)
    bend_tip: float = setting(0.05, "tie_bend_tip", "tie.bend_tip", "Bending stiffness EI at the tip (geometric in between)", "N·m²", 1e-5, 100)
    twist: float = setting(0.75, "tie_twist", "tie.twist", "Twist stiffness as GJ / EI", "", 0.01, 10, advanced=True)
    stretch: float = setting(1e4, "tie_stretch", "tie.stretch", "Axial stiffness EA (practically inextensible)", "N", 1, 1e8, advanced=True)
    angular_drag: float = setting(2.0, "tie_angular_drag", "tie.angular_drag", "Angular velocity decay rate", "1/s", 0, 100, advanced=True)
    inertia_radius: float = setting(0.02, "tie_inertia_radius", "tie.inertia_radius", "Radius for the rod segments' rotational inertia", "m",
                                    1e-4, 0.2, advanced=True, scale=1000, shown_unit="mm")


@dataclass(frozen=True, kw_only=True)
class ClothTie(_AnyTie):
    """Three columns of particles with shape matching."""

    mass: float = setting(0.002, "tie_mass", "tie.mass", "Mass of one cloth-tie particle", "kg", 1e-6, 1, scale=1000, shown_unit="g")
    shape: float = setting(200.0, "tie_shape", "tie.shape", "Shape-matching rate of the cloth tie", "1/s", 0, 1e5)


Tie = RodTie | ClothTie
