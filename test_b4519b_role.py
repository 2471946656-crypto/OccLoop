"""No held-out packets. Synthetic phase, symmetry, geometry, risk and masking tests."""
import unittest
import numpy as np
from b4518_core import same
from b4519b_reader import phase, evidence, read
from b4519b_design import parameters
from b4519b_matched import matched
from b4519b_motion import motion, LAWS, SPEED
from b4519b_score import contrast, pairsums


def axis(a):
    point = np.stack([np.cos(a), np.sin(a)], axis=-1)
    return np.stack([-point, point], axis=-2)


def take(kind, late):
    t = np.array([.375, 1.25 if late else .75, 1.625, 2.])
    common, split = motion(t, kind, .96, .81)
    z = common+np.array([1., -1.])[:, None]*split
    eyes = np.repeat(axis(z[:, :-1])[:, :, None], 2, 2)
    end = axis(z[:, -1])
    end[0] = end[0, ::-1].copy()
    return np.ones(2), axis(np.zeros(2)), end, eyes, late, np.full(2, 3)


class RoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = parameters()

    def test_motion_envelope(self):
        for label in LAWS:
            for u, v in ((.80, .65), (1.10, 1.05)):
                dt = .0001
                t = np.linspace(0., 2., 20001)
                common, split = motion(t, label, u, v)
                self.assertAlmostEqual(split[-1], np.pi/2)
                self.assertAlmostEqual(common[-1], .983*(v if label.startswith('F') else u))
                for turn in (common+split, common-split):
                    self.assertLess(abs(np.diff(turn)).max()/dt, SPEED+1.e-9)
                    self.assertLess(abs(np.diff(turn, 2)).max()/dt**2, SPEED*100+1.e-5)
        with self.assertRaises(ValueError):
            motion(t, 'bad', 1., 1.)

    def test_rejoin(self):
        t = np.array([.375, .75, 1.25, 1.625, 2.])
        x, y = motion(t, 'L', 1., .9)
        a, b = motion(t, 'R', 1., .9)
        same(y, b)
        same(x[2:], a[2:])
        self.assertGreater(abs(a[0]-x[0]), .2)

    def test_feature_symmetry(self):
        rng = np.random.default_rng(88)
        a, b = rng.normal(size=(2, 9, 2))
        h = np.arange(9)%2 > 0
        loc = [.55, 1.2]
        x = evidence(a, b, h, loc)
        same(x, -evidence(-a, -b, h, loc))
        same(x, evidence(a[:, ::-1], b[:, ::-1], h, loc))
        b[~h] += .19
        same(x, evidence(a, b, h, loc))

    def test_analytic_control_and_direction(self):
        for k in 'FLR':
            for late in (False, True):
                args = take(k, late)
                cost, vote = matched(*args)
                self.assertLess(cost.min(1).max(), 1.e-18)
                same(vote, [1, 0])
                output, _, _ = read(*args, self.spec)
                same(output[:, 0], vote)
                same(output[:, -1], vote)

    def test_input_labels_and_view_swap(self):
        args = list(take('F', True))
        a, x, _ = read(*args, self.spec)
        args[3] = args[3][:, :, ::-1, ::-1]
        b, y, _ = read(*args, self.spec)
        same(a, b)
        np.testing.assert_allclose(x, y, atol=1.e-10)
        args[2] = args[2][:, ::-1]
        c, _, _ = read(*args, self.spec)
        same(c, 1-a)

    def test_gate_not_a_schedule_alias(self):
        sample = np.zeros((2, 3, 2))
        sample[1, 1] = 1.28
        for late in (False, True):
            same(phase(sample, late, [.95, .95]), [not late, late])

    def test_changing_common_turn(self):
        left, right = (read(*take(k, True), self.spec) for k in 'LR')
        same(left[2][:, 0], [True, True])
        same(left[1][:, -1], right[1][:, -1])

    def test_mask_dominates_and_unknown_is_rejected(self):
        args = list(take('F', True))
        args[-1] = np.array([1, 2])
        value, _, _ = read(*args, self.spec)
        same(value, np.repeat([[0], [1]], 6, 1))
        args[-1][0] = 0
        with self.assertRaises(ValueError):
            read(*args, self.spec)
        args[-1][0] = 3
        args[1][0] = 0.
        with self.assertRaises(ValueError):
            read(*args, self.spec)

    def test_paired_reply_weight(self):
        # Both measurements of the correct bit are compared before both errors.
        case = np.zeros((7, 1), 'i4')
        a = np.zeros((1, 16, 2), bool)
        a[:, :, 1] = True
        b = ~a
        x = pairsums(a, b, case)
        same(x[0, 0, 0, 0], [0, 19, 1, 0])
        same(x.sum((0, 1, 2, 3)), [0, 304, 16, 0])

    def test_group_contrasts(self):
        for sign, status in [(1, 'better'), (0, 'unresolved'), (-1, 'worse')]:
            row = contrast(0, 'X', 'wrong', 'J', np.full(108, sign*20), 108)
            self.assertEqual(row['verdict'], status)
            self.assertEqual(row['gain_pp'], 100*sign)
            self.assertEqual(row['lower20'], row['upper20'])


if __name__ == '__main__':
    unittest.main()
