"""One simulation as one file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from lms.interop import npz
from lms.motion.rig import RigMotion
from lms.motion.skinning import to_world
from lms.physics import Physics
from lms.physics.bones.simulation import BoneSimulation
from lms.physics.composition import SCHEMA
from lms.physics.guides import part


def write_run(path: Path, run: BoneSimulation, motion: RigMotion, roll: str, physics: Physics, diagnostics: dict[str, Tensor],
              provenance: dict[str, Any], garment: dict[str, Any]) -> None:
    """Publish a run for playback and measurement.

    Bones are stored as local channels (float32) and guides in armature space (float16).
    physics is the requested configuration, which may differ from what the bone solver ran.
    diagnostics are per-frame series; garment holds mesh_garment.playback_arrays or nothing."""
    guides = run.guides
    rotation, location = run.channels(motion, roll)
    npz.write(path, dict(
        frames=list(run.frames), bones=[b.bone for b in guides.bones], groups=[b.group for b in guides.bones],
        q=rotation.float(), loc=location.float(), guides=to_world(run.x, torch.linalg.inv(motion.rig.world)).half(),
        guide_edges=torch.tensor([(e.a, e.b) for e in guides.edges if e.kind in ("hair", "column", "ring")], dtype=torch.int32),
        guide_groups=[part(g) for g in guides.group], params=json.dumps(SCHEMA.to_record(physics)), roll=roll,
        colliders=json.dumps([c.as_dict() for c in run.solver.colliders]), provenance=json.dumps(provenance), **garment,
        **{f"diag_{name}": series.float() for name, series in diagnostics.items()}))
