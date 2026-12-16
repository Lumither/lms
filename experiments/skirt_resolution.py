"""Does a finer skirt mesh cross the thighs less, at the same garment substeps?

Each level splits every skirt triangle in four.
Substeps stay fixed on purpose, so a finer mesh is also solved less completely:
a worse result here may be convergence, not resolution.

    uv run python -m experiments.skirt_resolution              # check and print the plan
    uv run python -m experiments.skirt_resolution --bake 0 1   # simulate or reuse, then measure
"""

import argparse

from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th
from lms.metrics import thigh_crossings
from lms.physics.presets import mesh_cloth

preset = mesh_cloth()
base = preset.replace(garment=preset.garment.replace(substeps=64))
variants = {level: base.replace(garment=base.garment.replace(skirt_levels=level)) for level in (0, 1, 2)}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--bake", nargs="+", type=int, default=[], metavar="LEVEL", choices=tuple(variants))
parser.add_argument("--frames", nargs=2, type=int, default=(4650, 4850), metavar=("FIRST", "LAST"))

if __name__ == "__main__":
    args = parser.parse_args()
    window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(*args.frames, warmup=60)
    print(window.plan({f"level {level}": physics for level, physics in variants.items()}))

    for level in args.bake:
        run = window.bake(variants[level])
        print(f"\nlevel {level}: {run}")
        print(thigh_crossings(run, frames=window.review))
