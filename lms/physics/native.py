"""ctypes bindings of csrc/, and the one place where tensors lend their memory to C++.

A kernel reads and writes tensor storage directly; nothing is copied on the way in or out.
`borrow` checks that this is sound, and `NativeStruct.point` keeps the tensors alive as long as the struct may use them.
The kernels run on the CPU and know nothing of autograd.
"""

from __future__ import annotations

import ctypes as ct
import functools
from typing import Any

import torch
from torch import Tensor

from lms.workspace import native_libraries

Pointer = ct.POINTER
D, I = Pointer(ct.c_double), Pointer(ct.c_int)
F, U64 = Pointer(ct.c_float), Pointer(ct.c_uint64)
# Element type behind each pointer. Bit masks are int64 tensors holding the kernel's uint64 bit patterns.
ELEMENT = {D: torch.float64, I: torch.int32, F: torch.float32, U64: torch.int64}


def borrow(tensor: Tensor, pointer: Any, name: str) -> Any:
    """A `pointer` (D, I, F or U64) to the tensor's own memory, valid while the caller keeps the tensor.

    Raises TypeError or ValueError instead of converting:
    a converted copy would silently lose what the kernel writes, and a detached one would silently lose gradients."""
    if tensor.dtype != ELEMENT[pointer]:
        raise TypeError(f"{name}: the kernel needs {ELEMENT[pointer]}, got {tensor.dtype}")
    if tensor.device.type != "cpu":
        raise ValueError(f"{name}: the kernels run on the CPU, got a tensor on {tensor.device}; move it with .cpu() first")
    if tensor.requires_grad:
        raise ValueError(f"{name}: the native kernels are not differentiable; pass name.detach() if no gradient is wanted "
                         "through this call")
    if not tensor.is_contiguous():
        raise ValueError(f"{name}: needs contiguous memory; pass .contiguous() for an input the kernel only reads")
    return ct.cast(tensor.data_ptr(), pointer)


def view(pointer: Any, *shape: int) -> Tensor:
    """C-owned memory as a tensor without copying. Only valid inside the call that received the pointer."""
    count = 1
    for n in shape:
        count *= n
    element = {D: ct.c_double, I: ct.c_int, F: ct.c_float}[type(pointer)]
    buffer = (element * count).from_address(ct.addressof(pointer.contents))
    return torch.frombuffer(buffer, dtype=ELEMENT[type(pointer)]).view(*shape)


class NativeStruct(ct.Structure):
    """A C struct whose array fields borrow tensors."""

    owners: dict[str, Tensor]  # by field name

    def point(self, **tensors: Tensor) -> None:
        """Point fields at tensors and keep those tensors alive with the struct.
        Afterwards change them only in place; a field must be pointed again at a replacement."""
        if not hasattr(self, "owners"):
            self.owners = {}
        types = {field[0]: field[1] for field in self._fields_}
        for name, tensor in tensors.items():
            setattr(self, name, borrow(tensor, types[name], name))
            self.owners[name] = tensor


class BoneConfig(NativeStruct):
    """csrc/bones.cpp Config."""

    _fields_ = [
        ("dt", ct.c_double), ("gravity", ct.c_double * 3), ("friction", ct.c_double),
        ("margin", ct.c_double), ("substeps", ct.c_int), ("iterations", ct.c_int),
    ]  # fmt: skip


class BoneSystem(NativeStruct):
    """csrc/bones.cpp System. Array shapes and units are documented there."""

    _fields_ = [
        ("n", ct.c_int), ("x", D), ("v", D), ("w", D), ("drag", D), ("a0", D), ("a1", D),
        ("f0", D), ("f1", D), ("nf", ct.c_int),
        ("ne", ct.c_int), ("edge", I), ("edge_data", D),
        ("nt", ct.c_int), ("tether", I), ("tether_length", D),
        ("nm", ct.c_int), ("cluster_start", I), ("cluster_index", I), ("cluster_rest", D),
        ("cluster_rate", D), ("cluster_q", D),
        ("no", ct.c_int), ("outside", I), ("outside_gap", D),
        ("ns", ct.c_int), ("segment", I), ("segment_radius", D), ("segment_mask", U64), ("slack", D),
        ("np", ct.c_int), ("pair", I),
        ("nc", ct.c_int), ("c0", D), ("c1", D), ("stats", D), ("debug", D),
        ("nr", ct.c_int), ("rod", I), ("rod_q", D), ("rod_omega", D), ("rod_data", D), ("rod_k0", D), ("rod_k1", D),
        ("nb", ct.c_int), ("bend", I), ("bend_data", D),
        ("nbody", ct.c_int), ("body_x", D), ("body_v", D), ("body_q", D), ("body_omega", D), ("body_data", D),
        ("body_k0", D), ("body_k1", D), ("body_end", I),
        ("nj", ct.c_int), ("joint", I), ("joint_data", D),
        ("nnode", ct.c_int), ("node", I), ("segment_body", I),
        ("nv", ct.c_int), ("volume", I), ("volume_data", D),
        ("mesh", ct.c_void_p), ("mesh0", D), ("mesh1", D), ("mesh_region", I), ("mesh_sided", I), ("nregion", ct.c_int),
        ("mesh_mask", U64), ("mesh_radius", D), ("mesh_slack", D), ("contact_compliance", D),
    ]  # fmt: skip


class MeshStruct(NativeStruct):
    """csrc/contact.h Mesh: vertices, triangles and their bounding-volume tree."""

    _fields_ = [
        ("nv", ct.c_int), ("x", D), ("nt", ct.c_int), ("tri", I), ("nn", ct.c_int), ("node", I), ("count", I),
        ("box", D), ("order", I),
    ]  # fmt: skip


BodyFunction = ct.CFUNCTYPE(None, ct.c_double, ct.c_double, ct.c_int, D, D)


class GarmentStruct(NativeStruct):
    """csrc/garment.cpp Garment."""

    _fields_ = [("n", ct.c_int), ("x", D), ("v", D), ("xp", D), ("w", D), ("pin0", D), ("pin1", D), ("rest", D),
                ("drag", D), ("aero", D), ("thick", D), ("nt", ct.c_int), ("tri", I), ("tri_data", D), ("tri_layer", I),
                ("ne", ct.c_int), ("edge", I), ("edge_data", D), ("nb", ct.c_int), ("bend", I), ("bend_data", D), ("body", Pointer(MeshStruct)), ("ext", BodyFunction),
                ("body_nodes", D), ("body0", D), ("body1", D), ("body_prev", D), ("friction", ct.c_double),
                ("band", ct.c_double), ("contact_tri", I), ("contact_n", D), ("cloth_thickness", ct.c_double),
                ("cloth_friction", ct.c_double), ("cloth_contact", ct.c_int), ("vert_layer", I), ("substeps", ct.c_int),
                ("iterations", ct.c_int), ("dt", ct.c_double), ("gravity", ct.c_double), ("stats", D), ("flag", I)]


@functools.cache
def bone_library() -> Any:
    """Guide solver and triangle trees. Raises FileNotFoundError if it is not built from the current sources."""
    lib = _load("bones")
    lib.xpbd_frame.argtypes = [Pointer(BoneConfig), Pointer(BoneSystem)]
    return lib


@functools.cache
def garment_library() -> Any:
    """Garment solver, winding numbers and signed distance, and its own copy of the triangle trees."""
    lib = _load("garment")
    lib.garment_frame.argtypes = [Pointer(GarmentStruct)]
    lib.garment_dihedral.argtypes = [D, D]
    lib.body_winding_prepare.argtypes = [Pointer(MeshStruct), D]
    lib.body_winding.argtypes = [Pointer(MeshStruct), D, ct.c_int, D, ct.c_double, D]
    lib.body_sdf.argtypes = [Pointer(MeshStruct), D, ct.c_int, D, ct.c_double, ct.c_double, D]
    return lib


def _load(name: str) -> Any:
    lib = ct.CDLL(str(native_libraries.require(name)))
    lib.mesh_skin.argtypes = [ct.c_int, D, I, F, ct.c_int, F, D]
    lib.mesh_build.argtypes = [Pointer(MeshStruct)]
    lib.mesh_refit.argtypes = [Pointer(MeshStruct)]
    lib.mesh_nearest_batch.argtypes = [Pointer(MeshStruct), ct.c_int, D, D, ct.c_double, D]
    for name in ("mesh_segment_query", "mesh_segment_brute"):
        getattr(lib, name).argtypes = [Pointer(MeshStruct), D, D, ct.c_double, ct.c_int, I, D]
        getattr(lib, name).restype = ct.c_int
    return lib
