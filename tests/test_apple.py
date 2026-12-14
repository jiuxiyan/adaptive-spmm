"""Run with python3 -m unittest discover -s tests -p test_apple.py."""
import sys
import unittest

import numpy as np
import scipy.sparse as sp


@unittest.skipUnless(sys.platform == "darwin", "macOS Accelerate only")
class TestAppleSparse(unittest.TestCase):
    def test_shapes(self):
        from spmm.apple import prepare
        rng = np.random.default_rng(311)
        matrices = [sp.csr_matrix((5, 9), dtype=np.float32),
                    sp.csr_matrix([[2, 0], [0, 0], [0, -3]], dtype=np.float32),
                    sp.random(23, 7, density=.25, format="csr",
                              dtype=np.float32, random_state=rng),
                    sp.random(7, 111, density=.25, format="csr",
                              dtype=np.float32, random_state=rng),
                    sp.random(1, 2049, density=.9, format="csr",
                              dtype=np.float32, random_state=rng)]
        for A in matrices:
            for k in (1, 2, 3, 7, 8, 16, 31, 32, 64, 129):
                with self.subTest(shape=A.shape, k=k):
                    op = prepare(A, k)
                    B = rng.standard_normal((A.shape[1], k), dtype=np.float32)
                    ref = A.astype(np.float64) @ B
                    Y = op(B)
                    Z = op(-B)
                    self.assertTrue(Y.flags.c_contiguous)
                    self.assertEqual(Y.dtype, np.float32)
                    self.assertFalse(np.shares_memory(Y, Z))
                    np.testing.assert_allclose(Y, ref, rtol=4e-5, atol=8e-5)
                    np.testing.assert_allclose(Z, -ref, rtol=4e-5, atol=8e-5)

    def test_bad_inputs(self):
        from spmm.apple import prepare
        A = sp.eye(4, format="csr", dtype=np.float32)
        with self.assertRaises(TypeError):
            prepare(A.astype(np.float64), 1)
        with self.assertRaises(ValueError):
            prepare(A, 0)
        for B in (np.zeros((3, 2), np.float32), np.zeros((4, 2), np.float64),
                  np.zeros((4, 2), np.float32, order="F")):
            with self.assertRaises(ValueError):
                prepare(A, 2)(B)


if __name__ == "__main__":
    unittest.main()
