"""Regression checks for numerical contact in one simulated path, in metres."""
from decimal import Decimal as D
import unittest

import numpy as np

from b4512_verify import primal
from b4518_margin import Margin, distance, clearance


class Contact(unittest.TestCase):
    def setUp(self):
        self.t = np.array([0., .375, 1.25, 2.])
        # Anonymous observed centres in one four-position assignment, DT 11.
        self.xy = np.array([
            [-0.06037457107952957, 0.02100050313679281],
            [-0.0543828765830562, -0.004168516052875308],
            [0.09140154457490735, 0.08635798719191949],
            [0.0823500025076348, -0.07335114023395711]
        ])

    def test_disks(self):
        a, b = (D(0), D(0)), (D(3), D(4))
        self.assertEqual(distance([(a, D(1))], [(b, D(2))]), D(2))
        self.assertEqual(distance([(a, D(3))], [(b, D(2))]), 0)
        self.assertEqual(distance([(a, D(4))], [(b, D(4))]), 0)

    def test_small_gap(self):
        result = clearance(self.xy, self.t)
        self.assertEqual(len(result), 5)
        self.assertAlmostEqual(float(result[0][0])*1.e9, 48.3841545, places=4)
        self.assertAlmostEqual(float(result[0][1])*1.e9, 125.1401545, places=4)
        self.assertAlmostEqual(float(result[-1][0])*1.e9, 3.608575, places=4)
        self.assertTrue(all(gap <= bound for gap, bound in result))

    def test_keep_both_audits(self):
        original = self.xy
        less = self.xy.copy()
        less[2, 1] -= .00001
        more = self.xy.copy()
        more[2, 1] += .00001
        batch = np.stack([original, less, more])
        strict = primal(batch, self.t, .16, .02)
        margin = Margin()
        public = margin(batch, self.t, .16, .02)
        np.testing.assert_array_equal(strict[:, 3], [False, True, False])
        np.testing.assert_array_equal(public[:, 3], [True, True, False])
        np.testing.assert_array_equal(strict[:, :3], public[:, :3])
        self.assertEqual(len(margin.retained), 1)

    def test_reverse_time(self):
        forward = clearance(self.xy, self.t)[0]
        reverse = clearance(self.xy[::-1], 2-self.t[::-1])[0]
        self.assertLess(abs(forward[0]-reverse[0]), D('1e-50'))
        self.assertEqual(forward[1], reverse[1])


if __name__ == '__main__':
    unittest.main()
