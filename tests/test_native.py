"""Kernels read and write the tensors they are given, or refuse them."""

from __future__ import annotations

import ctypes as ct
import gc
import unittest
import weakref

import torch

from lms.physics.native import BodyFunction, D, I, MeshStruct, borrow, view


class Borrowing(unittest.TestCase):
    def test_writes_reach_the_tensor(self) -> None:
        x = torch.zeros(2, 3, dtype=torch.float64)
        borrow(x, D, "x")[4] = 7.0
        self.assertEqual(x[1, 1], 7.0)

    def test_unsuitable_tensors_are_refused(self) -> None:
        x = torch.zeros(4, 3, dtype=torch.float64)
        cases = {"float32": (x.float(), D), "int64": (torch.zeros(3, dtype=torch.int64), I), "strided": (x[:, :2], D),
                 "transposed": (x.T, D), "gradient": (x.clone().requires_grad_(), D), "computed": (x.clone().requires_grad_() * 2, D)}
        if torch.backends.mps.is_available():
            cases["on the GPU"] = (torch.zeros(3, dtype=torch.int32, device="mps"), I)
        for name, (tensor, pointer) in cases.items():
            with self.subTest(name), self.assertRaises((TypeError, ValueError)) as refused:
                borrow(tensor, pointer, "positions")
            self.assertIn("positions", str(refused.exception))

    def test_a_struct_keeps_its_tensors_alive(self) -> None:
        struct = MeshStruct()
        x = torch.arange(3, dtype=torch.float64)
        alive = weakref.ref(x)
        struct.point(x=x)
        del x
        gc.collect()
        self.assertIsNotNone(alive())
        self.assertEqual([struct.x[k] for k in range(3)], [0, 1, 2])
        struct.point(x=torch.zeros(3, dtype=torch.float64))
        gc.collect()
        self.assertIsNone(alive())

    def test_callbacks_see_the_kernels_own_memory(self) -> None:
        def double(_start: float, _end: float, n: int, x, out) -> None:
            view(out, n, 7).copy_(view(x, n, 3).repeat(1, 3)[:, :7] * 2)

        points, answers = torch.arange(6, dtype=torch.float64).reshape(2, 3), torch.zeros(2, 7, dtype=torch.float64)
        BodyFunction(double)(0.0, 1.0, 2, borrow(points, D, "points"), borrow(answers, D, "answers"))
        self.assertEqual(answers[1].tolist(), [6, 8, 10, 6, 8, 10, 6])
        self.assertEqual(ct.sizeof(ct.c_double), 8)


if __name__ == "__main__":
    unittest.main()
