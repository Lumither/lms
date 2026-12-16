"""CPU Embree custom operator. Device transfers are explicit at this boundary."""

import ctypes as ct
import itertools
import os
import sys
import weakref

import torch
from torch import Tensor

from lms.workspace import native_libraries

from .scene import Scene

_handles: weakref.WeakValueDictionary[int, "Embree"] = weakref.WeakValueDictionary()
_keys = itertools.count(1)


def embree() -> str:
    """Blender's Embree on macOS, the system's elsewhere. EMBREE_LIBRARY overrides both."""
    if sys.platform != "darwin":
        return os.environ.get("EMBREE_LIBRARY", "libembree4.so.4")
    from lms.workspace.machine import embree_library

    return embree_library()


@torch.library.custom_op("luminous::trace", mutates_args=(), device_types="cpu")
def trace(rays: torch.Tensor, key: int, kind: int) -> tuple[torch.Tensor, torch.Tensor]:
    """[N,8] origin, direction, tmax, alpha variate -> face and (u,v,t,fringe)."""
    if rays.ndim != 2 or rays.shape[1] != 8 or rays.dtype != torch.float32:
        raise ValueError("Expected float32 [N,8] rays")
    if kind not in (0, 1, 2) or rays.shape[0] > 2**31 - 513:
        raise ValueError("Invalid trace batch")
    scene = _handles[key]
    rays = rays.contiguous()
    ids = torch.empty(len(rays), dtype=torch.int32, device="cpu")
    hits = torch.empty((len(rays), 4), dtype=torch.float32, device="cpu")
    scene.lib.trace_batch(
        scene.ptr,
        rays.data_ptr(),
        len(rays),
        kind,
        ids.data_ptr(),
        hits.data_ptr(),
        scene.threads,
    )
    return ids, hits


@trace.register_fake
def fake_trace(rays: Tensor, key: int, kind: int) -> tuple[Tensor, Tensor]:
    return (
        rays.new_empty((rays.size(0),), dtype=torch.int32),
        rays.new_empty((rays.size(0), 4)),
    )


class Embree:
    def __init__(self, scene: Scene, threads: int) -> None:
        self.lib = lib = ct.CDLL(str(native_libraries.require("trace")))
        ptr, integer = ct.c_void_p, ct.c_int
        lib.trace_create.argtypes = [
            ct.c_char_p,
            integer,
            integer,
            integer,
            ptr,
            ptr,
            ptr,
            ptr,
        ]
        lib.trace_create.restype = ptr
        lib.trace_destroy.argtypes = [ptr]
        lib.trace_destroy.restype = None
        lib.trace_batch.argtypes = [ptr, ptr, integer, integer, ptr, ptr, integer]
        lib.trace_error.restype = ct.c_char_p
        self.buffers = scene.cpu_buffers()
        self.threads = threads
        self.ptr = lib.trace_create(
            os.fsencode(embree()),
            len(self.buffers[0]),
            len(self.buffers[1]),
            threads,
            *(a.data_ptr() for a in self.buffers),
        )
        if not self.ptr:
            raise RuntimeError(lib.trace_error().decode())
        self._release = weakref.finalize(self, lib.trace_destroy, self.ptr)
        self.key = next(_keys)
        _handles[self.key] = self

    def refit(self) -> None:
        self.lib.trace_refit.argtypes = [ct.c_void_p]
        self.lib.trace_refit.restype = ct.c_int
        if self.lib.trace_refit(self.ptr):
            raise RuntimeError(self.lib.trace_error().decode())

    def __call__(
        self,
        origins: Tensor,
        directions: Tensor,
        variate: Tensor,
        kind: int = 0,
        far: float = 5000.0,
    ) -> tuple[Tensor, Tensor]:
        rays = torch.cat(
            (origins, directions, torch.full_like(variate, far), variate), dim=-1
        )
        ids, hit = trace(rays.cpu(), self.key, kind)
        return ids.to(rays.device), hit.to(rays.device)
