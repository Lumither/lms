"""What hair, cloth and tie collide with. Settings are here, the geometry and queries in the modules beside."""

from lms.physics.contact.settings import (
    BodyContact,
    BoneContact,
    Capsules,
    FittedCapsules,
    GridSDF,
    HybridContact,
    NeuralSDF,
    PmxCapsules,
    SkinnedMesh,
    SkinnedSurface,
)

__all__ = ["BodyContact", "BoneContact", "Capsules", "FittedCapsules", "GridSDF", "HybridContact", "NeuralSDF", "PmxCapsules", "SkinnedMesh",
           "SkinnedSurface"]
