"""One complete, immutable description of a simulation.

    Physics(
        garment=MeshGarment(body_contact=GridSDF(), substeps=192),
        tie=RodTie(rows=9),
        hair=None,                                  # not simulated
        contact=FittedCapsules(percentile=75),
        solver=Solver(start=RampFromBindPose(frames=45)),
    )

Every part is optional except what it is made of: leave one out for its default, or give None to switch it off.
lms.physics.presets has tested starting points, and `replace` derives variants from them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from lms.configuration import Choice, ConfigError, Configuration, choice, group, setting
from lms.physics.cloth import Garment, LatticeSkirt, MeshGarment
from lms.physics.contact import BoneContact, Capsules, FittedCapsules, HybridContact, PmxCapsules, SkinnedSurface
from lms.physics.hair import Hair, RodHair, ShapeHair, TreeHair
from lms.physics.schema import Schema
from lms.physics.tie import ClothTie, RodTie, Tie

# ---------------------------------------------------------------------------
# Time and solver


@dataclass(frozen=True, kw_only=True)
class PlaceOnFirstPose(Configuration):
    """Put the cloth rigidly on the first pose and let it settle there. A raised leg can start inside the skirt."""


@dataclass(frozen=True, kw_only=True)
class RampFromBindPose(Configuration):
    """Settle in the bind pose, then ease the rig into the first pose. Recommended."""

    frames: int = setting(45, "init_frames", "solver.init_frames", "Synthetic frames that ease the rig from the bind pose into the first pose; "
                          "not recorded and not part of the motion", "frames", 1, 600)


@dataclass(frozen=True, kw_only=True)
class ContinueFrom(Configuration):
    """Restore the state saved by a full-motion bake of a preset."""

    preset: str = setting("m07-fitted", "init_reference", "solver.init_reference", "Preset whose full-motion bake provides the checkpoints",
                          advanced=True)


Start = PlaceOnFirstPose | RampFromBindPose | ContinueFrom


def _has_segments(p: Physics) -> bool:
    return isinstance(p.hair, RodHair | ShapeHair) or isinstance(p.tie, ClothTie)


def _has_rods(p: Physics) -> bool:
    return isinstance(p.hair, TreeHair | RodHair) or isinstance(p.tie, RodTie)


@dataclass(frozen=True, kw_only=True)
class Solver(Configuration):
    """Time stepping of everything on bones, and how every simulation starts."""

    substeps: int = setting(16, "substeps", "solver.substeps", "Solver substeps per animation frame", "", 1, 256)
    iterations: int = setting(10, "iterations", "solver.iterations", "Constraint iterations per substep", "", 1, 200)
    gravity: float = setting(9.81, "gravity", "solver.gravity", "Gravitational acceleration (downward)", "m/s²", 0, 50)
    frame_rate: float = setting(30.0, "frame_rate", "solver.frame_rate", "Animation frames per second; fixed, because motions are recorded at 30",
                                "1/s", 30, 30, advanced=True)
    settle: int = setting(30, "settle", "solver.settle", "Frames simulated without motion before the clip starts (at the first pose, "
                          "or at the bind pose when ramping)", "frames", 0, 600, advanced=True)
    start: Start = choice(RampFromBindPose(), Choice(
        "init", "solver.init", "Start of a simulation: place the cloth rigidly on the first pose, ease the rig from the bind pose into it (ramp), "
        "or restore a reference full-motion bake's state (checkpoint)",
        {"place": PlaceOnFirstPose, "ramp": RampFromBindPose, "checkpoint": ContinueFrom}, "ramp", rebuilds_guides=False))
    compensation: int = setting(8, "compensate", "solver.compensate",
                                "Rest compensation rounds: pre-load gravity so the bind pose holds the authored shape (0 = off)", "rounds", 0, 64)
    compensation_relax: float = setting(0.5, "compensate_relax", "solver.compensate_relax",
                                        "Relaxation of shape-matching rest updates during compensation", "", 0, 1, advanced=True)
    rod_compensation_relax: float = setting(1.0, "rod_compensate_relax", "solver.compensate_relax_rods",
                                            "Relaxation of rod rest-curvature updates during compensation", "", 0, 1, advanced=True, needs=_has_rods)
    segment_compliance: float = setting(1e-7, "stretch", "solver.segment_compliance",
                                        "Compliance of hair segments (ShapeHair, RodHair) and ClothTie columns", "m/N", 0, 1, advanced=True,
                                        scale=1e6, shown_unit="µm/N", needs=_has_segments)


# ---------------------------------------------------------------------------
# The whole

GarmentT = TypeVar("GarmentT", bound=Garment | None, default=Garment | None, covariant=True)


@dataclass(frozen=True, kw_only=True)
class Physics(Configuration, Generic[GarmentT]):
    """Raises ConfigError for parts that cannot work together.
    A value that only matters to a part switched off here, such as the hair's collision masks without hair, changes nothing.

    The type remembers the garment: presets.mesh_cloth() is a Physics[MeshGarment],
    so that its garment's own settings are known to editors and type checkers."""

    garment: GarmentT = choice(LatticeSkirt(), Choice(
        "cloth_model", "garment.model", "Cloth representation: the bone lattice, or the PMX garment simulated as triangle-mesh cloth (skirt and overlay)",
        {"lattice": LatticeSkirt, "mesh": MeshGarment}, "lattice", ("cloth", "skirt.enabled", "Simulate the skirt (and the panels, if enabled)")))
    tie: Tie | None = choice(ClothTie(), Choice(
        "tie_model", "tie.model", "Tie model: a Cosserat rod (recommended) or a three-column cloth", {"rod": RodTie, "cloth": ClothTie}, "cloth",
        ("tie", "tie.enabled", "Simulate the tie")))
    hair: Hair | None = choice(None, Choice(
        "hair_model", "hair.model", "Hair model: tree (direct Cosserat rods, recommended), rod (Gauss-Seidel rods), shape (multi-resolution "
        "shape matching)", {"tree": TreeHair, "rod": RodHair, "shape": ShapeHair}, "shape", ("hair", "hair.enabled", "Simulate the twin tails")))
    contact: BoneContact = choice(PmxCapsules(), Choice(
        "contact", "contact.method", "What hair, tie and lattice skirt collide with: PMX capsules, capsules fitted to the character, "
        "the animated surface (research), or hybrid (research)",
        {"pmx": PmxCapsules, "fitted": FittedCapsules, "mesh": SkinnedSurface, "hybrid": HybridContact}, "pmx"))
    solver: Solver = group(Solver())

    @property
    def has_lattice(self) -> bool:
        return isinstance(self.garment, LatticeSkirt)

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.tie, RodTie) and isinstance(self.hair, RodHair):
            raise ConfigError("tie: RodTie needs the tree solver; use TreeHair or ShapeHair with it")
        if isinstance(self.garment, MeshGarment) and isinstance(self.garment.body_contact, Capsules) \
                and not isinstance(self.contact, FittedCapsules | HybridContact):
            raise ConfigError("garment.body_contact: Capsules are those of `contact`, which must be FittedCapsules or HybridContact")

    def differences(self, baseline: Physics) -> list[str]:
        """Every setting that differs from `baseline`, as `name: old -> new`, by the names files and the command line use."""
        return SCHEMA.difference(baseline, self)


SCHEMA: Schema[Physics] = Schema(
    Physics, ("solver", "contact", "skirt", "panels", "tie", "hair", "hair.shape", "hair.rod", "garment", "garment.skirt", "garment.overlay", "hair.contact"),
    {"cloth_radius": ("skirt_radius", "panel_radius"), "tie_thickness": ("tie_radius",)})  # names in old runs and commands


def bones_of(physics: Physics) -> Physics:
    """The part solved on bones: no skirt when it is a mesh garment, which has its own solver."""
    return physics.replace(garment=None) if isinstance(physics.garment, MeshGarment) else physics
