"""How close do the thighs come to each other, and which hip rotation would change it?

A measurement written from scratch on recorded motion, without simulating anything.
It also asks for the gradient of the closest distance with respect to the thigh bones.

    uv run python -m experiments.thigh_clearance [--frames 4650 4850]
"""

import argparse

import torch

from lms import Clip, Frames
from lms.assets import PatchworkStaccato, YYB10th
from lms.motion.skinning import skin_points, to_world
from lms.motion.surface_recording import SurfaceRecording

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--frames", nargs=2, type=int, default=(4650, 4850), metavar=("FIRST", "LAST"))


def thigh_points(recording: SurfaceRecording, bone: str, count: int = 300) -> torch.Tensor:
    """Evenly picked vertices of the thigh skin that follow mostly one bone."""
    skin = torch.unique(recording.tris[recording.in_region("thigh") & recording.in_material("body01")]).long()
    strongest = recording.weights_index[skin].gather(1, recording.weights[skin].argmax(1, keepdim=True))[:, 0]
    mine = skin[strongest == recording.bones.index(bone)]
    return mine[torch.linspace(0, len(mine) - 1, count).long()]


if __name__ == "__main__":
    frames = Frames(*parser.parse_args().frames)
    recording = SurfaceRecording.load(Clip.open(character=YYB10th, motion=PatchworkStaccato).surface)
    bones = recording.skin[frames.first : frames.last + 1].double().requires_grad_()  # [frame, bone, 3, 4]
    left, right = (to_world(skin_points(recording.rest[p], recording.weights_index[p], recording.weights[p], bones), recording.world)
                   for p in (thigh_points(recording, "足D.L"), thigh_points(recording, "足D.R")))
    print(f"left thigh {tuple(left.shape)}, {left.dtype} on {left.device}")

    clearance = torch.cdist(left, right).amin((1, 2))  # [frame] metres
    closest = int(clearance.argmin())
    print(f"frames {frames}: closest {1000 * clearance.min():.1f} mm at frame {frames.first + closest}, "
          f"median {1000 * clearance.median():.1f} mm")
    push = torch.autograd.grad(clearance[closest], bones)[0][closest]
    influence = push.flatten(1).norm(dim=1)
    print("bones that change it most:", ", ".join(recording.bones_j[k] for k in influence.topk(3).indices))
