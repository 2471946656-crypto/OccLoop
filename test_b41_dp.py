import unittest
from itertools import combinations, permutations

import numpy as np

from b40_noise import two as original
from b41_dp import two


def exhaustive(z, a, b, i, j):
    """Independently enumerate complete paths in entrance identity order."""
    orders = np.array(list(permutations(range(len(a)))))
    pa = np.repeat(orders, len(orders), axis=0)
    pb = np.tile(orders, (len(orders), 1))
    times = [-.3, -.2, i/8, j/8, 1.2, 1.3]
    dt = np.diff(times)
    costs = []
    for label in orders:
        exit_order = label.argsort()
        path = np.stack(np.broadcast_arrays(
            z[3], z[4], a[pa], b[pb], z[5, exit_order], z[6, exit_order]), axis=1)
        velocity = np.diff(path, axis=1) / dt[None, :, None, None]
        dwell = (dt[1:] + dt[:-1]) / 2
        change = np.diff(velocity, axis=1)**2
        costs.append((change.sum(axis=(2, 3)) / dwell).sum(axis=1).min())
    return costs


class VerifyDP(unittest.TestCase):
    def test_complete_paths(self):
        rng = np.random.default_rng(4101)
        for n in (2, 3, 4):
            z = rng.normal(size=(3, 10, n, 2))
            a, b = rng.normal(size=(2, 3, n, 2))
            for i, j in ((3, 5), (3, 6), (0, 8)):
                expected = [exhaustive(x, y, w, i, j) for x, y, w in zip(z, a, b)]
                np.testing.assert_allclose(two(z, a, b, i, j), expected, rtol=1e-12)

    def test_b40_equivalence(self):
        rng = np.random.default_rng(4102)
        z = rng.normal(size=(258, 10, 3, 2))
        a, b = rng.normal(size=(2, 258, 3, 2))
        for i, j in combinations(range(9), 2):
            np.testing.assert_array_equal(two(z, a, b, i, j), original(z, a, b, i, j))

    def test_unsupported(self):
        z = np.zeros((2, 10, 5, 2))
        with self.assertRaises(ValueError):
            two(z, z[:, 0], z[:, 1], 3, 5)
        with self.assertRaises(ValueError):
            two(z[:, :, :2], z[:, 0, :2], z[:, 1, :2], 5, 3)
