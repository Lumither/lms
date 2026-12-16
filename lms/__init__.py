"""Small experiments on recorded MMD clips.

    from lms import Clip
    from lms.assets import PatchworkStaccato, YYB10th
    from lms.metrics import thigh_crossings
    from lms.physics.presets import mesh_cloth

    window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(4650, 4850, warmup=60)
    run = window.bake(mesh_cloth())
    print(thigh_crossings(run, frames=window.review))

Run scripts from the repository root with `uv run python -m experiments.<name>`.
Importing this package or printing a plan never starts Blender, trains or simulates.
See docs/experiment-api.md.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from lms.clip import Clip, Window
    from lms.engine.run import Run
    from lms.evaluation import Evaluation
    from lms.frames import Frames
    from lms.physics import Physics

__all__ = ["Clip", "Evaluation", "Frames", "Physics", "Run", "Window"]
_HOME = {"Clip": "lms.clip", "Window": "lms.clip", "Frames": "lms.frames", "Physics": "lms.physics", "Run": "lms.engine.run", "Evaluation": "lms.evaluation"}


def __getattr__(name: str) -> Any:
    """Load the public names on first use.
    Blender imports lms submodules in a Python without the simulation's dependencies."""
    if name not in _HOME:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(_HOME[name]), name)
