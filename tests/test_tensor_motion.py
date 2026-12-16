"""Transforms and skinning: correct, batched and differentiable."""

from __future__ import annotations

import unittest

import torch

from lms.frames import Frames
from lms.motion import rotations
from lms.motion.rig import load_rig_motion
from lms.motion.skinning import SkinMotion, skin_points, to_world
from lms.motion.surface_recording import SurfaceRecording
from lms.physics.cloth.embedding import render_positions
from lms.physics.contact.character_surface import CharacterSurface
from tests.recordings import RIG_RECORDING, SURFACE_RECORDING, have_recordings

REAL = torch.float64


def random_rotations(*shape: int) -> torch.Tensor:
    q = torch.randn(*shape, 4, dtype=REAL)
    return rotations.quaternion_matrices(q / q.norm(dim=-1, keepdim=True))


class Rotations(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def test_quaternions_round_trip_in_every_branch(self) -> None:
        half_turns = torch.stack([torch.diag(torch.tensor(d, dtype=REAL)) for d in ((1, -1, -1), (-1, 1, -1), (-1, -1, 1), (1, 1, 1))])
        R = torch.cat((random_rotations(200), half_turns))
        torch.testing.assert_close(rotations.quaternion_matrices(rotations.matrix_quaternions(R)), R)

    def test_batches_equal_single_calls(self) -> None:
        M = torch.eye(4, dtype=REAL).repeat(5, 7, 1, 1)
        M[..., :3, :3], M[..., :3, 3] = random_rotations(5, 7), torch.randn(5, 7, 3, dtype=REAL)
        pivots = torch.randn(7, 3, dtype=REAL)
        together = rotations.blend_matrices(M, pivots, 0.3)
        torch.testing.assert_close(together, torch.stack([rotations.blend_matrices(m, pivots, 0.3) for m in M]))

    def test_easing_meets_its_ends(self) -> None:
        M = torch.eye(4, dtype=REAL).repeat(6, 1, 1)
        M[:, :3, :3], M[:, :3, 3] = random_rotations(6), torch.randn(6, 3, dtype=REAL)
        pivots = torch.randn(6, 3, dtype=REAL)
        torch.testing.assert_close(rotations.blend_matrices(M, pivots, 0.0), torch.eye(4, dtype=REAL).expand(6, 4, 4))
        torch.testing.assert_close(rotations.blend_matrices(M, pivots, 1.0), M)

    def test_transport_takes_one_vector_to_the_other(self) -> None:
        a, b = (v / v.norm(dim=-1, keepdim=True) for v in torch.randn(2, 50, 3, dtype=REAL))
        b[0] = -a[0]
        torch.testing.assert_close((rotations.transport(a, b) @ a[..., None])[..., 0], b)

    def test_gradients(self) -> None:
        R = random_rotations(4).requires_grad_()
        self.assertTrue(torch.autograd.gradcheck(lambda m: rotations.quaternion_matrices(rotations.matrix_quaternions(m)), (R,)))


class Skinning(unittest.TestCase):
    def test_gradients_reach_rest_weights_and_bones(self) -> None:
        torch.manual_seed(1)
        rest, weights = torch.randn(5, 3, dtype=REAL, requires_grad=True), torch.rand(5, 4, dtype=REAL, requires_grad=True)
        bones = torch.randn(2, 6, 3, 4, dtype=REAL, requires_grad=True)  # two poses
        index = torch.randint(0, 6, (5, 4))
        self.assertEqual(skin_points(rest, index, weights, bones).shape, (2, 5, 3))
        self.assertTrue(torch.autograd.gradcheck(lambda r, w, b: skin_points(r, index, w, b), (rest, weights, bones)))

    @have_recordings
    def test_native_and_tensor_skinning_agree_with_blender(self) -> None:
        surface = SurfaceRecording.load(SURFACE_RECORDING)
        stored = SkinMotion.recorded(surface)
        body = CharacterSurface(surface)
        used = torch.unique(surface.tris[surface.collide]).long()
        frames = [0, 2921]
        bones = torch.stack([stored.bones(f) for f in frames])
        points = to_world(skin_points(surface.rest[used], surface.weights_index[used], surface.weights[used], bones), surface.world)
        for k, frame in enumerate(frames):
            torch.testing.assert_close(points[k], body.pose(frame), rtol=0, atol=1e-9)
        from lms.interop import npz

        evaluated = npz.read(SURFACE_RECORDING, "check_frames", "check_positions")
        blender = to_world(evaluated["check_positions"][evaluated["check_frames"].tolist().index(2921)][used].double(), surface.world)
        self.assertLess(float((points[1] - blender).norm(dim=1).max()), 1e-6)


@have_recordings
class Recording(unittest.TestCase):
    def test_poses_are_views_of_one_tensor(self) -> None:
        motion = load_rig_motion(RIG_RECORDING)
        poses = motion.poses(Frames(100, 119))
        self.assertEqual((poses.shape[0], poses.dtype), (20, REAL))
        self.assertEqual(poses.data_ptr(), motion.deltas[100].data_ptr())
        with self.assertRaises(ValueError):
            motion.poses(Frames(7400, 7500))


class Embedding(unittest.TestCase):
    def test_playback_and_measurement_draw_the_same_garment(self) -> None:
        from lms.interop.garment_embedding import render_positions as playback_positions

        torch.manual_seed(3)
        tri = torch.randint(0, 30, (40, 3), dtype=torch.int32)
        bary = torch.rand(50, 3)
        arrays = dict(garment_x=torch.randn(2, 30, 3).half(), garment_origin=torch.randn(2, 3), garment_tri=tri,
                      garment_embed_tri=torch.randint(0, 40, (50,), dtype=torch.int32), garment_embed_bary=bary / bary.sum(1, keepdim=True),
                      garment_embed_offset=0.01 * torch.randn(50))
        together = render_positions(arrays)
        self.assertEqual(together.shape, (2, 50, 3))
        for k in range(2):
            drawn = torch.from_numpy(playback_positions({n: a.numpy() for n, a in arrays.items()}, k))
            torch.testing.assert_close(drawn, together[k], rtol=0, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
