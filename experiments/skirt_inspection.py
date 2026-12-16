"""Where do skirt, thigh and hair get in each other's way during the high kicks?

Opens the bone lattice and the triangle mesh side by side in slots A and B, with a shot that follows the left thigh
and bookmarks on frames that looked suspicious in earlier runs. Those are places to look, not findings.

    uv run python -m experiments.skirt_inspection                    # check and print the plan
    uv run python -m experiments.skirt_inspection --open             # open the runs that exist
    uv run python -m experiments.skirt_inspection --bake-missing --open --renderer luminous
"""

import argparse

from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th, YYBBone
from lms.evaluation import Camera, Evaluation, Overlay, Renderer
from lms.physics.presets import bone_lattice, mesh_cloth

REVIEW = (4650, 4850)
BOOKMARKS = {4706: "Skirt folds", 4744: "Hair near arm", 4817: "Inspect thigh and skirt"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--open", action="store_true", help="open Blender; needs both runs")
parser.add_argument("--bake-missing", action="store_true", help="simulate what no finished run covers, about two minutes each")
parser.add_argument("--renderer", type=Renderer, default=Renderer.SOLID, choices=tuple(Renderer))
parser.add_argument("--frame", type=int, default=4817)

if __name__ == "__main__":
    args = parser.parse_args()
    window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(*REVIEW, warmup=60)
    variants = {"mesh": mesh_cloth(), "lattice": bone_lattice()}
    print(window.plan(variants))
    for frame, label in BOOKMARKS.items():
        print(f"  {frame}  {label}")

    if args.bake_missing:
        runs = {name: window.bake(physics) for name, physics in variants.items()}
    else:
        runs = {name: run for name, physics in variants.items() if (run := window.find(physics))}
    if args.open:
        if missing := variants.keys() - runs.keys():
            parser.error(f"no finished run for {', '.join(sorted(missing))}; add --bake-missing")
        review = Evaluation(window)
        review.compare(runs["mesh"], runs["lattice"])  # overlays need the triangle mesh, so it comes first
        review.camera = Camera.track(YYBBone.LEFT_THIGH, height=0.9)
        for frame, label in BOOKMARKS.items():
            review.bookmark(frame, label)
        review.open(frame=args.frame, renderer=args.renderer, overlays=[Overlay.CROSSINGS, Overlay.STRAIN])
