"""What an experiment may write without casts or ignores. Pyright must accept every line."""

from typing import assert_type

from lms import Clip, Frames, Physics, Run
from lms.assets import Motion, PatchworkStaccato, Pivots, YYB10th, YYBBone
from lms.evaluation import Camera, Evaluation, Overlay, Renderer, View
from lms.physics import RampFromBindPose, Solver
from lms.physics.cloth import LatticeSkirt, MeshGarment
from lms.physics.contact import Capsules, FittedCapsules, GridSDF, NeuralSDF, SkinnedMesh
from lms.physics.hair import TreeHair
from lms.physics.presets import bone_lattice, mesh_cloth
from lms.physics.tie import RodTie

base = mesh_cloth()
assert_type(base, Physics[MeshGarment])
assert_type(base.garment, MeshGarment)
variants = {
    label: base.replace(garment=base.garment.replace(body_contact=contact))
    for label, contact in {"mesh": SkinnedMesh(), "capsules": Capsules(), "grid": GridSDF(), "neural": NeuralSDF(), "none": None}.items()
}
assert_type(variants, dict[str, Physics[MeshGarment]])
warp = base.garment.skirt.replace(warp=3000)
stiffer = base.replace(garment=base.garment.replace(skirt=warp), hair=None)

whole = Physics(
    garment=MeshGarment(body_contact=GridSDF(), substeps=192),
    tie=RodTie(rows=9),
    hair=TreeHair(tail="straight"),
    contact=FittedCapsules(percentile=75),
    solver=Solver(start=RampFromBindPose(frames=45)),
)
assert_type(bone_lattice().garment, LatticeSkirt)
mixed: dict[str, Physics] = {"lattice": bone_lattice(), "mesh": base, "stiffer": stiffer, "whole": whole}

spin = Motion(id="spin", name="Spin", file="Spin/spin.vmd", pivots=Pivots.STOCK, windows={"turn": Frames(3, 9)})


def review(runs: dict[str, Run]) -> None:
    window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(4650, 4850, warmup=60)
    print(window.plan(mixed), window.plan(variants))
    look = Evaluation(window)
    look.compare(runs["mesh"], runs["lattice"])
    look.camera = Camera.track(YYBBone.LEFT_THIGH, view=View.LEFT, height=0.9)
    look.open(frame=4817, renderer=Renderer.SOLID, overlays=[Overlay.CROSSINGS])
