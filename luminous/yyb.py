"""What Luminous assumes about YYB Hatsune Miku 10th v1.02: the order, role and look of its materials, its eyes, its stand.

Every mesh the renderer receives carries a part number.
Parts 0 to 30 are the PMX materials in file order, and the parts after them are the display stand.
luminous/native/trace.cpp and trace.metal repeat the numbers of the transparent parts.
Standard library only, so that the Blender add-on can carry a copy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

Color = tuple[float, float, float]

CYAN, PINK = (0.12, 0.9, 1.0), (1.0, 0.15, 0.42)


@dataclass(frozen=True)
class Material:
    name: str  # PMX name
    roughness: float
    blend: bool = False  # drawn with its texture's opacity
    glow: Color | None = None  # tint of the emission in other viewers; Luminous has its own emission settings


MATERIALS = (
    Material("body01", 0.42), Material("face01", 0.43), Material("eyeball", 0.43), Material("oral cavity", 0.43), Material("eyes", 0.43),
    Material("face02", 0.43, True), Material("tooth", 0.43), Material("tongue", 0.43), Material("Facial01", 0.43, True),
    Material("Facial02", 0.43, True), Material("HL", 0.43, True), Material("C01", 0.29), Material("C02", 0.29), Material("C03", 0.23),
    Material("C04", 0.23), Material("q01", 0.29), Material("q02", 0.29), Material("q03", 0.29), Material("q04", 0.29, glow=CYAN),
    Material("Hair01", 0.23, True), Material("Hair02", 0.23), Material("Hairshadow", 0.29, True), Material("Hair03", 0.23, True),
    Material("C05", 0.23, glow=CYAN), Material("C06", 0.23, True), Material("C07", 0.23), Material("q201", 0.24, True),
    Material("q202", 0.24, True), Material("q203", 0.24, glow=PINK), Material("q301", 0.24, True, PINK), Material("q302", 0.24, True, CYAN),
)  # fmt: skip
NAMES = tuple(material.name for material in MATERIALS)
STAND = len(MATERIALS)  # first part of the stand; also used for the floor
PAINTED_SHADOW = NAMES.index("Hairshadow")  # darkens the skin behind it and is never seen itself
IRIS = NAMES.index("eyes")

# Parts each emission setting lights.
CYAN_GLOW = tuple(NAMES.index(name) for name in ("q04", "C05", "q302"))
PINK_GLOW = tuple(NAMES.index(name) for name in ("q203", "q301"))
STAND_GLOW = (STAND + 4, STAND + 5)

# Centre of each virtual cornea from the mean of its iris vertices, right eye then left eye.
# Fitted by eye to one tilted still, in Luminous units (1200 per metre); it moves with the iris but does not turn with the head.
CORNEA_OFFSET = ((-1.168966291908987, -1.383400465312775), (0.14515503970062582, -1.6005826977451534))


@dataclass(frozen=True)
class StandDisc:
    """An elliptical slab: a top and a side, which are two parts."""

    radius: float
    top: float  # Luminous y, which points down
    depth: float  # y extent of the ellipse's front
    height: float
    color: Color  # linear
    roughness: float


@dataclass(frozen=True)
class StandRing:
    """A thin ring lying on the stand, one part."""

    radius: float
    thickness: float
    color: Color
    roughness: float


DISCS = (
    StandDisc(418, 2220, 56, 39, (0.37867625092984036, 0.5795466117825252, 0.7226724536002546), 0.16),
    StandDisc(417, 2254, 56, 9, (0.011881334434813665, 0.030256518852388652, 0.08241420588845923), 0.2),
    StandDisc(413, 2250, 56, 6, (0.0006381828421670219, 0.5295232224172772, 0.6592239918133873), 0.14),
    StandDisc(408, 2218, 55, 5, (0.4761772653974402, 0.6455552724449345, 0.7518950805830509), 0.27),
)
RINGS = (
    StandRing(392, 3.0, (0.8591735696585323, 0.8591735696585323, 0.9322768502645428), 0.34),
    StandRing(371, 1.6, (0.006584957382581685, 0.6523701054108211, 0.598941789493296), 0.24),
    StandRing(340, 1.4, (0.5113978188848795, 0.5795466117825252, 0.6870308121546249), 0.22),
)


def parts(names: Sequence[str]) -> list[int] | None:
    """The part of each material slot of a YYB 10th mesh, or None if a name belongs to another character."""
    if not names or any(name not in NAMES for name in names):
        return None
    return [NAMES.index(name) for name in names]
