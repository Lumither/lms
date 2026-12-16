"""Shared device selection for CLI and external Blender jobs."""

import torch


def choose(device: str) -> torch.device:
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if device == "auto":
        device = next(k for k, v in available.items() if v)
    if not available[device]:
        raise RuntimeError(
            f"{device} unavailable. Available: {[k for k, v in available.items() if v]}"
        )
    return torch.device(device)
