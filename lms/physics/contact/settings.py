"""What the cloth and hair collide with.

Two independent choices:

- **BoneContact** is for everything simulated on bones: hair, tie and the lattice skirt.
- **BodyContact** is for the triangle-mesh garment, which asks one body for distances at arbitrary points.
"""

from __future__ import annotations

from dataclasses import dataclass

from lms.configuration import Configuration, setting

# ---------------------------------------------------------------------------
# Hair, tie and lattice skirt


@dataclass(frozen=True, kw_only=True)
class _AnyBoneContact(Configuration):
    friction: float = setting(0.3, "friction", "contact.friction", "Coulomb friction coefficient for all contacts (one value for every part)",
                              "", 0, 2)
    margin: float = setting(0.004, "margin", "contact.margin", "Extra contact distance added to every pair", "m", 0, 0.05,
                            scale=1000, shown_unit="mm")
    embedded: float = setting(0.02, "embedded", "contact.embedded", "Rest overlap beyond which a segment/body pair is disabled as attached",
                              "m", 0, 0.2, advanced=True, scale=1000, shown_unit="mm")


@dataclass(frozen=True, kw_only=True)
class _Capsules(Configuration):
    masks_cloth: bool = setting(False, "cloth_pmx_masks", "contact.pmx_masks_cloth",
                                "Apply the PMX non-collision masks to skirt, panels and tie", needs=lambda p: p.has_lattice or p.tie is not None)
    masks_hair: bool = setting(False, "hair_pmx_masks", "hair.contact.pmx_masks",
                               "Apply the PMX non-collision masks to hair (the trunk ignores the hands)", needs=lambda p: p.hair is not None)
    tie_hits_chest: bool = setting(False, "tie_chest", "tie.chest_contact", "Let the tie hit the upper-chest proxy (the PMX masks it)",
                                   advanced=True, needs=lambda p: p.tie is not None)


@dataclass(frozen=True, kw_only=True)
class _Fitted(Configuration):
    percentile: float = setting(50.0, "contact_fit", "contact.fit_percentile",
                                "Fitted capsules: percentile of the region's radial distances used as radius", "%", 1, 100)
    sleeves: bool = setting(False, "contact_sleeves", "contact.sleeves", "Fitted capsules: add one capsule per big sleeve")


@dataclass(frozen=True, kw_only=True)
class _Surface(Configuration):
    ignore_inner_layers: bool = setting(True, "surface_inner", "contact.ignore_inner_layers",
                                        "Surface contact: ignore inward-facing inner layers (sleeve, collar)", advanced=True)
    cloth_thickness: float = setting(0.006, "cloth_thickness", "contact.surface_thickness_cloth",
                                     "Surface contact thickness of skirt and panel segments", "m", 0, 0.1, advanced=True, scale=1000,
                                     shown_unit="mm", needs=lambda p: p.has_lattice)
    hair_thickness: float = setting(0.015, "hair_thickness", "hair.contact.surface_thickness", "Surface contact thickness of a hair guide",
                                    "m", 0, 0.2, advanced=True, scale=1000, shown_unit="mm", needs=lambda p: p.hair is not None)


@dataclass(frozen=True, kw_only=True)
class PmxCapsules(_Capsules, _AnyBoneContact):
    """The model's own collision capsules and spheres."""


@dataclass(frozen=True, kw_only=True)
class FittedCapsules(_Fitted, _Capsules, _AnyBoneContact):
    """Capsules on the same bones, with radii fitted to the character's surface."""


@dataclass(frozen=True, kw_only=True)
class SkinnedSurface(_Surface, _AnyBoneContact):
    """The animated character surface only. Research."""


@dataclass(frozen=True, kw_only=True)
class HybridContact(_Surface, _Fitted, _Capsules, _AnyBoneContact):
    """The surface for torso, hips, neck and shoulders, fitted capsules for limbs, hands and head. Research."""


BoneContact = PmxCapsules | FittedCapsules | SkinnedSurface | HybridContact

# ---------------------------------------------------------------------------
# Triangle-mesh garment


@dataclass(frozen=True, kw_only=True)
class SkinnedMesh(Configuration):
    """The exact skinned lower body, signed by its winding number. Runs inside the native solver."""


@dataclass(frozen=True, kw_only=True)
class Capsules(Configuration):
    """The same capsules the bones use, which must be FittedCapsules or HybridContact."""


@dataclass(frozen=True, kw_only=True)
class GridSDF(Configuration):
    """Distances stored on a grid per body region. Needs `experiments.fit_body_fields grid` once."""


@dataclass(frozen=True, kw_only=True)
class NeuralSDF(Configuration):
    """Distances from a small network per body region. Needs a trained network, see experiments/fit_body_fields.py.
    Its sign errors make it unsafe on its own."""


BodyContact = SkinnedMesh | Capsules | GridSDF | NeuralSDF
