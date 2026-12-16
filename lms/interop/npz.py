"""NPZ archives as tensors, and tensors as NPZ archives.

PyTorch is loaded by the first function that needs tensors, so that metadata can be read without it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from lms.workspace.files import pending

if TYPE_CHECKING:
    from torch import Tensor


def read(path: Path, *names: str) -> dict[str, Any]:
    """The named arrays of an archive, or all of them.

    Numbers become tensors of the stored dtype that own their memory.
    Text becomes a str or a list of str."""
    with np.load(path) as archive:
        return {name: _from_numpy(archive[name]) for name in names or archive.files}


def read_plain(path: Path, *names: str) -> dict[str, Any]:
    """The named entries as Python numbers, text and nested lists. For small entries such as metadata."""
    with np.load(path) as archive:
        return {name: archive[name].tolist() for name in names}


def names(path: Path) -> list[str]:
    with np.load(path) as archive:
        return list(archive.files)


def _from_numpy(array: np.ndarray) -> Tensor | str | list[str]:
    import torch

    if array.dtype.kind in "US":
        return str(array) if array.ndim == 0 else [str(s) for s in array.ravel()]
    # np.load returns a fresh array each time, so the tensor is its only owner.
    return torch.from_numpy(np.ascontiguousarray(array))


def write(path: Path, arrays: Mapping[str, Any]) -> None:
    """Write tensors, numbers, strings and lists of strings, compressed.

    The file appears under its name only when complete, also when two processes write it at once."""
    from torch import Tensor

    plain: dict[str, Any] = {name: a.numpy() if isinstance(a, Tensor) else np.array(a) for name, a in arrays.items()}
    with pending(path) as temporary:
        np.savez_compressed(temporary, **plain)
