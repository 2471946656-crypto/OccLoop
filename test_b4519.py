import unittest
import numpy as np

from b4518_core import digest, same
from b4519_motion import SPEED, LAWS, angles
from b4519_policy import features, turns, decide, predict
from b4519_fit import ridge, PLAN, HERE


class RiskTests(unittest.TestCase):
    def test_lock(self):
        self.assertEqual(digest(HERE/'plan.md'), PLAN)

    def test_endpoint_velocity_and_entry(self):
        t = np.linspace(0., 2., 20001)
        for law in LAWS:
            for u in [.8, 1.1]:
                shared, split = angles(t, law, u, 1.05)
                self.assertAlmostEqual(split[-1], np.pi/2)
                if not law.startswith('F'):
                    self.assertAlmostEqual(shared[-1], u*.983)
                else:
                    self.assertAlmostEqual(shared[-1], 1.05*.983)
                for a in [shared+split, shared-split]:
                    self.assertFalse(a[:120].any())
                    self.assertLessEqual(np.max(abs(np.diff(a)*1e4)), SPEED+1.e-8)
                    self.assertLessEqual(np.max(abs(np.diff(a, n=2)*1e8)), 100*SPEED+.0001)

    def test_prefix_collision(self):
        t = np.linspace(.3645, .3855, 9)
        f, g = angles(t, 'F', .922, .77)
        a, b = angles(t, 'C', .922, .77)
        c, d = angles(t, 'D', .922, .77)
        same(f+g, a)
        same(b, d)
        self.assertFalse(b.any())
        self.assertGreater(abs(f+g-c).min(), .15)
        self.assertGreater(abs(f-g-a).min(), 1.1)

    def test_fold_and_invariance(self):
        eye = np.array([[.43, .57], [-.55, .51], [-.6, -.57], [.2, .4]])
        x = np.zeros((4, 2, 2, 2))
        x[:, :, 1, 0], x[:, :, 1, 1] = np.cos(eye), np.sin(eye)
        e = np.zeros((4, 2, 2))
        e[:, 1, 0] = 1.
        target = features(eye)
        np.testing.assert_allclose(target[[0, 3], :2], 0.)
        for t in [x, x[:, ::-1], x[:, :, ::-1]]:
            np.testing.assert_allclose(features(turns(np.ones(4), e[:, ::-1], t)), target, atol=1.e-14)
        with self.assertRaises(ValueError):
            turns(np.ones(4), e, x[:, :1])
        with self.assertRaises(ValueError):
            turns(np.ones(4), e*0, x)

    def test_regression_and_ties(self):
        x = np.ones((8, 5))
        y = np.tile([1., -1.], (8, 1))
        model = dict(I=ridge(x[:, :3], y), Full=ridge(x, y))
        same(predict(x, model['Full']), y)
        centers = np.array([[[0., 0.], [1., 0.]]])
        eyes = np.repeat(centers[:, None], 2, 1)
        choice, _, _ = decide(np.ones(1), centers, eyes, model)
        same(choice, np.ones_like(choice))


if __name__ == '__main__':
    unittest.main()
