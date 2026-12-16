"""Does the garment pass through the thighs less with a more accurate body query?

Only the body the garment collides with varies.
Its mesh, materials, resolution, substeps, start and the hair and tie stay those of mesh_cloth.

    uv run python -m experiments.body_contact                        # check and print the plan
    uv run python -m experiments.body_contact --bake capsules mesh   # simulate or reuse, then measure
    uv run python -m experiments.body_contact --open capsules mesh   # and compare the two in Blender
"""

import argparse

from lms import Clip
from lms.assets import PatchworkStaccato, YYB10th
from lms.metrics import layer_crossings, thigh_crossings
from lms.physics.contact import Capsules, GridSDF, NeuralSDF, SkinnedMesh
from lms.physics.presets import mesh_cloth

base = mesh_cloth()
contacts = {
    "mesh": SkinnedMesh(),
    "capsules": Capsules(),
    "grid": GridSDF(),
    "neural": NeuralSDF(),
}
variants = {label: base.replace(garment=base.garment.replace(body_contact=contact)) for label, contact in contacts.items()}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--bake", nargs="+", default=[], metavar="QUERY", choices=tuple(variants))
parser.add_argument("--open", nargs=2, default=[], metavar="QUERY", choices=tuple(variants))
parser.add_argument("--frames", nargs=2, type=int, default=(4650, 4850), metavar=("FIRST", "LAST"))

if __name__ == "__main__":
    args = parser.parse_args()
    window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(*args.frames, warmup=60)
    print(window.plan(variants))

    runs = {label: window.bake(variants[label]) for label in dict.fromkeys((*args.bake, *args.open))}
    for label, run in runs.items():
        print(f"\n{label}: {run}")
        print(thigh_crossings(run, frames=window.review))
        print(layer_crossings(run, frames=window.review))
    if args.open:
        window.compare(*(runs[label] for label in args.open))
