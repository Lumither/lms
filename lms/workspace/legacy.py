"""Results kept under the numbered folders of earlier versions. The only place that knows those folders.

They are read and never written, moved or deleted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lms.frames import Frames
from lms.workspace.paths import GENERATED

# Scenes from before inputs were recorded, and the only assets they can show.
# They can be watched, but whether today's code would build the same is not established.
SCENE_INPUTS = {"model": "2e75f6284bc17c3f331e66e3d4f2e55f04b0dd427c0a5fca0751a5371fab8853",
                "motion": "b8ac31fdfd67506f9b408f9aebbb22be3eddd6d5b7493bfaeef210be8060ab8a"}
MOTION_SCENES = {"aligned": "M01-Motion/M01-Motion-Aligned.blend", "stock": "M01-Motion/M01-Motion.blend"}
BULLET_SCENES = {("aligned", "full"): "M03-Motion/M03-full.blend", ("aligned", "677-736"): "M03-Motion/M03-turn.blend",
                 ("aligned", "2576-2635"): "M03-Motion/M03-foot.blend", ("stock", "2576-2635"): "M03-Motion/M03-foot-orig.blend"}
SCENE_FRAMES = Frames(0, 7449)

MMD_TOOLS_ARCHIVES = GENERATED / "M01-Motion"


def motion_scene(wanted: Path, record: dict[str, Any]) -> Path | None:
    """An old scene to watch while the one `wanted` for these inputs does not exist."""
    return _scene(wanted, record, MOTION_SCENES.get(record["pivots"]))


def bullet_scene(wanted: Path, record: dict[str, Any]) -> Path | None:
    """Old bakes started 60 frames before the window."""
    frames, warmup = record["frames"], record["warmup"]
    name = frames if frames == "full" else f"{frames[0]}-{frames[1]}"
    return _scene(wanted, record, BULLET_SCENES.get((record["pivots"], name)) if frames == "full" or warmup == 60 else None)


def _scene(wanted: Path, record: dict[str, Any], old: str | None) -> Path | None:
    if old is None or wanted.exists() or record["inputs"] != SCENE_INPUTS or not (GENERATED / old).is_file():
        return None
    print(f"{record['kind']:9} playing  {GENERATED / old}, built before inputs were recorded")
    return GENERATED / old


def result(path: Path, old: str) -> Path:
    """`path`, or its predecessor gen/`old` while only that exists.
    For files whose content is part of a run's identity, so either is safe to use."""
    predecessor = GENERATED / old
    return predecessor if predecessor.exists() and not path.exists() else path
