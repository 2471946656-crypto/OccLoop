"""Small artificial examples for the post-score B45.15d decomposition."""
import unittest

import numpy as np

from b4515d_decompose import decompose, inspect_branches, pair_anchor


class Accounting(unittest.TestCase):
    def test_components(self):
        # Both outputs predict a change. Only the direction differs.
        realized = np.array([[[1., 0., 0.], [0., 1., 0.]]])
        outputs = np.array([[[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]])
        actual = decompose(outputs, realized)
        np.testing.assert_allclose(actual[0], [[0., .1], [0., 1.9], [1.5, .5]])

    @staticmethod
    def mirrored():
        # Two groups, six complementary pairs each. Last three per group
        # have the wrong direction even when the status bit is truthful.
        n = 2
        def reflect(vals):
            a = np.tile(vals, (n, 1)).astype(bool)
            return np.stack([a, a[:, ::-1]], -1)
        good = reflect([1, 1, 1, 0, 0, 0])
        accept = reflect([1, 0, 1, 0, 1, 0])
        truth = np.broadcast_to([0, 1], good.shape).astype(bool)
        bit = truth ^ good
        before = truth[..., None]
        after = np.stack([~good, good], -1)
        event = np.stack([before & ~after, ~before & after, before == after], -1).astype(float)
        p = np.stack([np.where(good, .475, .025), np.where(good, .025, .475), np.full(good.shape, .5)], -1)
        return np.repeat(p[..., None, :], 4, -2), accept, event, after, bit, truth

    def test_pair_bound(self):
        out = pair_anchor(*self.mirrored())
        self.assertEqual(out['pairs'], 12)
        self.assertEqual([out[k] for k in ('accept_good','reject_good','accept_bad','reject_bad')],
                         [4, 2, 2, 4])
        self.assertAlmostEqual(out['gate_error'], (4*.05+6*.5+2*.95)/12)
        self.assertAlmostEqual(out['brier_floor'], 1-(.475**2+.025**2+.5**2))
        self.assertAlmostEqual(sum(out['excess'].values()), 0.)

    def test_pair_reject_axis_swap(self):
        args = list(self.mirrored())
        args[1] = args[1].swapaxes(0, 1)
        with self.assertRaises(AssertionError):
            pair_anchor(*args)

    def test_pair_reject_mismatched_decisions(self):
        args = list(self.mirrored())
        args[1][0, 0, 0] ^= True
        with self.assertRaises(AssertionError):
            pair_anchor(*args)

    def test_require_opposite_boolean_truths(self):
        args = list(self.mirrored())
        truth = args[-1].copy()
        truth[0, 0, 0] = truth[0, -1, 1] = True
        args[-1] = truth
        with self.assertRaises(AssertionError):
            pair_anchor(*args)

    def test_clean_branch_accounting(self):
        # Second case is harmed by the decoder even with a truthful reply.
        d = dict(ignore=[[1, 1], [0, 0], [1, 1]], gate=[[1, 1], [1, 0], [1, 1]],
                 anchor=[[0, 0], [1, 0], [0, 1]], direct=[[1, 0], [0, 1], [1, 1]])
        use = np.zeros((3, 5), dtype=bool)
        use[1, 0] = True
        use[1:, 3] = True
        def evaluate():
            return inspect_branches(lambda k: np.array(d[k], bool), use, np.ones((3, 4)),
                                    np.zeros(3, bool), True)
        out = evaluate()
        self.assertEqual(out['accepted']['anchor_harm'], [1, 0])
        self.assertEqual(out['ineligible']['anchor_fix'], [1, 1])
        self.assertEqual(out['declined']['anchor_fix'], [1, 0])
        d['direct'][1][0] = 1
        with self.assertRaises(AssertionError):
            evaluate()


if __name__ == '__main__':
    unittest.main()
