"""Unit checks of the standalone two-schedule audit on invented inputs."""
import unittest
import numpy as np
from b4519_ceiling import count_shard, label, reports


class CeilingTests(unittest.TestCase):
    def test_nearest_unique_and_bounded(self):
        physical = np.array([[[-.09, 0.], [.09, 0.]]])
        np.testing.assert_array_equal(label(physical[:, ::-1], physical), [1])
        with self.assertRaises(ValueError):
            label(physical+.025, physical)
        with self.assertRaises(ValueError):
            label(physical[:, [1, 1]], physical)

    def test_perfect_selector_does_not_repair_double_errors(self):
        # World 1 exchanges endpoints. Camera answers have no access to this bit.
        xy = np.array([[-.09, 0.], [.09, 0.]])
        physical = np.broadcast_to(xy, (40, 2, 11, 2, 2)).copy()
        physical[:, 1, 10] = xy[::-1]
        raw = dict(actual=physical, flip=np.ones(40, int))
        n = 10240
        out = dict(prefix=np.broadcast_to(xy, (40, 2, 5, 2, 2)), tail=xy[None],
                   lookup=np.zeros((2, n, 4), int), policies=np.zeros((n, 2, 8, 2), int),
                   margins=np.zeros((n, 2, 3)), mask=np.full((n, 2), 3),
                   choice=np.zeros((n, 12), int), address=np.zeros((n, 2), int))
        out['choice'][:, 1] = 1
        out['margins'][:, :, 2] = 4.
        values = count_shard(raw, out)
        self.assertEqual(values[..., 0].sum(), n)
        self.assertEqual(values[..., 1].sum(), n//2)
        self.assertEqual(values[..., 2].sum(), n//2)
        self.assertEqual(values[..., 4].sum(), 0)
        out['policies'][:, 1, 4, :] = 1
        values = count_shard(raw, out)
        self.assertEqual(values[..., 1].sum(), 0)
        self.assertEqual(values[..., 4].sum(), n//2)
        out['mask'][1, 0] = 1
        with self.assertRaises(AssertionError):
            count_shard(raw, out)

    def test_count_shared_F_once_per_trial(self):
        cube = np.zeros((180, 6, 2, 2, 14), int)
        cube[:, :, :, 0, 0] = 32
        cube[:, :, :, 1, 0] = 96
        cube[:, 0, :, 0, 1] = 1
        cube[:, 0, :, 0, 3] = 1
        cube[:, 2, :, 1, 1] = 2
        cube[:, 2, :, 1, 3] = 2
        totals, per_group = reports(np.arange(180), cube)
        self.assertEqual(len(totals), 108)
        self.assertEqual(len(per_group), 2160)
        for row in totals:
            if row['panel'] == 'All':
                self.assertEqual(row['both_wrong'], 180 if row['trial'][0] == 'D' else 540)
                self.assertEqual(row['floor_higher'], 180)


if __name__ == '__main__':
    unittest.main()
