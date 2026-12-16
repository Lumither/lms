"""Ray backend selection and optional synchronized stage measurements."""

from dataclasses import dataclass
from time import perf_counter

import torch
from torch import Tensor

from .metal import Metal
from .scene import Scene
from .shading import RayQuery
from .tracing import Embree


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


@dataclass
class Stage:
    seconds: float = 0.0
    rays: int = 0
    batches: int = 0


class TimedQuery:
    """Opt-in synchronization for diagnostics only. Includes host transfers."""

    def __init__(self, query: RayQuery) -> None:
        self.query = query
        self.stages = {k: Stage() for k in ("camera", "bounce", "shadow")}

    def __call__(
        self,
        origins: Tensor,
        directions: Tensor,
        variate: Tensor,
        kind: int = 0,
        far: float = 5000.0,
    ) -> tuple[Tensor, Tensor]:
        sync(origins.device)
        start = perf_counter()
        result = self.query(origins, directions, variate, kind, far)
        sync(origins.device)
        stage = self.stages[("camera", "bounce", "shadow")[kind]]
        stage.seconds += perf_counter() - start
        stage.rays += len(origins)
        stage.batches += 1
        return result

    def report(self, total: float) -> dict[str, object]:
        return {
            "queries": {
                k: {
                    "batches": v.batches,
                    "rays": v.rays,
                    "seconds": round(v.seconds, 6),
                }
                for k, v in self.stages.items()
            },
            "tensor_and_dispatch_s": round(
                total - sum(v.seconds for v in self.stages.values()), 6
            ),
        }


@dataclass
class Backend:
    name: str
    query: Metal | Embree
    fallback: str = ""


def select(scene: Scene, threads: int, requested: str) -> Backend:
    if requested not in ("auto", "embree", "metal"):
        raise ValueError(f"Invalid ray backend {requested}")
    if requested == "metal" and scene.device.type != "mps":
        raise ValueError("Metal ray queries require Apple MPS shading")
    reason = ""
    if scene.device.type == "mps" and requested != "embree":
        try:
            return Backend("metal", Metal(scene))
        except (RuntimeError, OSError) as exc:
            if requested == "metal":
                raise
            reason = str(exc)
    return Backend("embree4-cpu", Embree(scene, threads), reason)
