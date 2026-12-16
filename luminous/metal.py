"""Direct MPS storage interop. Loading this module does not require Metal."""

from pathlib import Path

import torch
from torch import Tensor

from lms.workspace import native_libraries

from .scene import Scene

KERNEL = Path(__file__).with_name("native") / "trace.metal"


class Metal:
    def __init__(self, scene: Scene) -> None:
        if scene.device.type != "mps":
            raise ValueError("Expected MPS scene tensors")
        torch.classes.load_library(str(native_libraries.require("metal")))
        indices = scene.faces[:, :3].contiguous()
        # The one-time BVH build uses a dedicated command buffer. All ray
        # queries after this point share the current PyTorch MPS stream.
        torch.mps.synchronize()
        self.handle = torch.classes.luminous_metal.Scene(
            scene.vertices,
            indices,
            scene.faces,
            scene.layouts,
            scene.atlas,
            KERNEL.read_text(),
        )

    def refit(self) -> None:
        torch.mps.synchronize()
        self.handle.refit()

    def __call__(
        self,
        origins: Tensor,
        directions: Tensor,
        variate: Tensor,
        kind: int = 0,
        far: float = 5000.0,
    ) -> tuple[Tensor, Tensor]:
        rays = torch.cat(
            (origins, directions, torch.full_like(variate, far), variate), 1
        )
        return self.handle.trace(rays, kind)
