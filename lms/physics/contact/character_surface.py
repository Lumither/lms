"""The character's skinned triangles, searchable at any recorded frame."""

from __future__ import annotations

import torch
from torch import Tensor

from lms.motion.skinning import SkinMotion, bone_pivots
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.contact.triangle_tree import SkinnedVertices, TriangleTree
from lms.physics.native import bone_library


class CharacterSurface(TriangleTree):
    """A subset of the recorded character's triangles in world space; the body's collision surface by default.

    `rest` [n, 3] is the bind pose in armature space; `region` indexes `regions` per triangle."""

    def __init__(self, recording: SurfaceRecording, select: Tensor | None = None) -> None:
        self.recording = recording
        select = recording.collide if select is None else select
        used, corners = torch.unique(recording.tris[select], return_inverse=True)
        used = used.long()
        self.rest = recording.rest[used]
        self.weights_index, self.weights = recording.weights_index[used], recording.weights[used]
        self.region, self.regions = recording.tri_region[select], recording.regions
        self.motion = SkinMotion(recording.skin, recording.frames,
                                 bone_pivots(self.weights_index, self.weights, self.rest, recording.skin.shape[1]))
        library = bone_library()
        self.skinned = SkinnedVertices(library, self.rest, self.weights_index, self.weights, recording.world)
        super().__init__(library, self.skinned.at(recording.skin[0]), corners)

    def pose(self, frame: int, blend: float = 1.0) -> Tensor:
        """Move to a recorded frame, or blend < 1 of the way from the bind pose. Returns `x`, which the next call changes."""
        self.move(self.skinned.at(self.motion.bones(frame, blend)))
        return self.x


def thigh_skin(recording: SurfaceRecording) -> CharacterSurface:
    """The character's own thigh skin: no garter band, no closed collision mesh."""
    return CharacterSurface(recording, recording.in_region("thigh") & recording.in_material("body01"))
