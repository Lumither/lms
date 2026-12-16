"""Mistakes a type checker must find. tests/test_typing.py runs Pyright on this file and expects one error on every marked line."""

from lms import Clip, Physics
from lms.assets import Motion, PatchworkStaccato, YYB10th, YYBBone
from lms.evaluation import Camera, Evaluation, Overlay
from lms.physics.cloth import MeshGarment
from lms.physics.contact import FittedCapsules, GridSDF, PmxCapsules
from lms.physics.hair import TreeHair
from lms.physics.presets import bone_lattice, mesh_cloth

mesh, lattice = mesh_cloth(), bone_lattice()

mesh.garment.replace(substep=64)  # wrong: misspelled field
mesh.garment.replace(substeps="64")  # wrong: text for a number
mesh.garment.replace(body_contact=PmxCapsules())  # wrong: a bone contact for the garment
MeshGarment(body_contact="grid")  # wrong: a name instead of a value
TreeHair(tail="curly")  # wrong: not a choice
lattice.garment.replace(substeps=64)  # wrong: the lattice has no substeps of its own
lattice.replace(garment=MeshGarment())  # wrong: another garment type; build a new Physics for that
Physics(contact=GridSDF())  # wrong: a garment contact for the bones
Physics(hair=FittedCapsules())  # wrong: not hair
Clip.open(character="yyb-10th", motion=PatchworkStaccato)  # wrong: an id instead of a character
Motion(id="x", name="X", file="x.vmd", pivot="stock")  # wrong: misspelled field
window = Clip.open(character=YYB10th, motion=PatchworkStaccato).window(0, 10)
window.bake("mesh-cloth")  # wrong: a name instead of physics
Evaluation(window).open(renderer="solid")  # wrong: text instead of Renderer.SOLID
Evaluation(window).open(overlays=[Overlay.DEPTH])  # wrong: no such overlay
Camera.track(YYBBone.LEFT_ELBOW)  # wrong: no such name
