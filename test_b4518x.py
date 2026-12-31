"""Enumerate ideal informative and silent exposures without evaluation data."""
import unittest
import numpy as np
from b4518_core import digest, same
from b4518d_eyes import MENU
from b4518x_design import HERE, PLAN, flip_one, timing_q, SHAPE
from b4518x_audit import source_ids, histogram
from b4518x_score import classes, pick


class HiddenEvents(unittest.TestCase):
    def test_registered(self):
        self.assertEqual(digest(HERE/'plan.md'), PLAN)

    def test_known_and_unknown_locations(self):
        l, r, w = np.indices((4, 4, 2)).reshape(3, -1)
        for early in [False, True]:
            critical = [0, 1] if early else [2, 3]
            def exposure(t):
                shape = [w ^ (side == t) for side in (l, r)]
                return np.column_stack(shape) if t in critical else np.zeros((32, 2), int)
            frames = [exposure(t) for t in range(4)]
            q = np.equal(*frames[0].T).astype(int)
            for action in (np.zeros(32, int), np.ones(32, int), q):
                middle = np.where(action[:, None] == 1, frames[2], frames[1])
                received = np.column_stack([action, frames[0], middle, frames[3]])
                self.assertFalse((received[::2] == received[1::2]).all(1).any())
                for panel in (0, 1):
                    keep = (l != r) == panel
                    d = received[keep]
                    blank = np.zeros(len(d), int)
                    truth = w[keep]
                    guess = np.zeros((len(d), 8, 2), int)
                    ref, loss, mixed, count, shared = classes(blank[:, None], d, truth, blank, blank, guess)
                    two = action is q or (early == (action[0] == 0))
                    target = 2 if two or panel == 0 else 6
                    self.assertEqual(loss.sum(), target)
                    table = histogram(d@(2**np.arange(7)), blank, truth, blank == 0, num=1)
                    self.assertEqual(int(shared.sum()), int(count.sum()))
                    self.assertEqual(table['lower'][0], target)
                    self.assertEqual(table['conflicts'][0], mixed.sum())
                    self.assertEqual(table['classes'][0], len(ref))
                    self.assertEqual(table['ambiguous'][0], count.sum())

    def test_cannot_use_location_in_a_tie(self):
        a = np.zeros(2, int)
        words = a[:, None]
        with self.assertRaises(AssertionError):
            classes(words, words, np.array([0, 1]), a, a, np.array([1, 0]))

    def test_q_is_invariant_to_permutations(self):
        p = np.zeros((4, 2, 2, 2))
        p[:, 0, 1] = [1., 0.]
        p[:, 1, 1] = [[1, 0], [1, 1], [0, 1], [-1, 2]]
        for v in (p, p[:, ::-1], p[:, :, ::-1]):
            late, value = timing_q(v)
            same(late, np.array([1, 1, 0, 0]))
            np.testing.assert_allclose(value, [0, .5, 1., .8])
        with self.assertRaises(ValueError):
            timing_q(p[:, :1])

    def test_three_assemblies(self):
        case = np.indices(SHAPE).reshape(7, -1)
        i, rig, mode, _, left, right, w = case
        raw = dict(link=np.arange(40*2*2*6*6).reshape(40, 2, 2, 6, 6),
                   flip=1+np.arange(40) % 4)
        for slots in MENU:
            primary = flip_one(raw, slots, case)
            duplicate, marks = source_ids(raw, case, slots)
            same(primary, duplicate)
            for j, event in enumerate((left, right)):
                second = pick(raw['link'], raw['flip'], i, rig, mode, event, w, slots)
                same(second, primary[:, :, j])
                self.assertFalse(marks[j][:, [0, 1, 2, 3, 4, 8]].any())
                self.assertTrue((marks[j].sum(1) <= 1).all())


if __name__ == '__main__':
    unittest.main()
