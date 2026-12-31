"""Blind two-disagreement diagnostic uses no hidden event labels."""
import unittest
from types import SimpleNamespace
import numpy as np
from b4518x_warning import warning, after_observations


class WarningTests(unittest.TestCase):
    @staticmethod
    def sequences():
        z = np.zeros((5, 3, 2, 2, 2))
        z[..., 1, 0] = 1.
        for i in range(4):
            z[i, :i, 1, 1] = [0., 1.]
        z[4, :, 1, 1] = [1., -1.]
        return z

    def test_swap_and_strict_threshold(self):
        x = self.sequences()
        for batch in (x, x[:, ::-1, ::-1], x[:, :, :, ::-1], x*1.5):
            np.testing.assert_array_equal(warning(batch), [0, 0, 1, 1, 0])

    def test_three_completed_pairs(self):
        rec = SimpleNamespace(_eye=self.sequences()[2].transpose(1, 0, 2, 3), _count=7)
        with self.assertRaises(ValueError):
            after_observations(rec)
        for n in (8, 9):
            rec._count = n
            self.assertTrue(after_observations(rec))

    def test_invalid_measurement(self):
        with self.assertRaises(ValueError):
            warning(self.sequences()[:, :2])
        x = self.sequences()
        x[0, 2, 1, 1] = x[0, 2, 1, 0]
        with self.assertRaises(ValueError):
            warning(x)


if __name__ == '__main__':
    unittest.main()
