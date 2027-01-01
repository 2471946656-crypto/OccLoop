"""Constructed checks, independent of the fresh B45.19d render."""
import unittest
import numpy as np
from b4519d_motion import motion
from b4519d_features import RATE, LAG, stereo, fold
from b4519d_fit import estimate
from b4519d_live import SPEC, Query, JointQuery, replay, JointObserver
from b4519d_policy import template, score, covariances, decisions, HEADS, TAU2, signal
from b4519d_score import contrast, join, V, CASE, ROWS, groups, CLOCKS
from b4519d_design import design, optical


def xy(a):
    z = np.stack([np.cos(a), np.sin(a)], -1)
    return np.stack([-z, z], -2)


def example():
    speed = np.ones(5)
    origin = np.zeros((5, 2, 8))
    pair = np.array([.358, -.699])*RATE
    eyes = xy(np.broadcast_to(np.r_[pair, .9][None, :, None], (5, 3, 2)))
    views = np.zeros((5, 2, 2, 8))
    views[..., 0] = pair[None, :, None]+np.array([0., .084])[None, :, None]
    return [speed, xy(np.zeros(5)), xy(np.full(5, .7)), eyes, False,
            np.array([3, 3, 1, 2, 3]), np.array([0, 0, 0, 1, 1]), np.array([2, 0, 2, 2, 3]),
            origin, views, np.ones((5, 2)), np.array([0, 1, 2, 3, 0]), SPEC]


class JointTests(unittest.TestCase):
    def test_split(self):
        _, d, _, model = design()
        self.assertEqual(model, SPEC)
        self.assertEqual(len(set(d['seed'])), 80)
        for s in [0, 1]:
            np.testing.assert_array_equal(((d['short'] == s) & d['keep']).reshape(4, 20).sum(1), 9)
        self.assertEqual((model['still'], model['moving']), (7680, 30720))

    def test_analytic_motion(self):
        times = np.linspace(0., 2., 20001)
        for law in ['FCT', 'D']:
            for cut in [0, 1]:
                a, b = motion(times, law, cut, .93, .82)
                self.assertAlmostEqual(a[-1], .983*(.82 if law == 'FCT' else .93))
                self.assertAlmostEqual(b[-1], np.pi/2)
                self.assertLessEqual(abs(np.diff(a+b)).max(), .0001*RATE+1.e-12)
                h = 5400 if law == 'FCT' else 14600
                self.assertAlmostEqual(b[h+40], b[h-40])
                self.assertGreaterEqual(np.diff(b).min(), -1.e-12)
                self.assertGreaterEqual(np.diff(a).min(), -1.e-12)

    def test_template(self):
        for split in ['F', 'DCT']:
            for late in [False, True]:
                for short in [0, 1]:
                    a, b = motion(np.array([.375, 1.25 if late else .75, 1.625, 2.]),
                                  split, short, .84, 1.03)
                    for spin in [-1., 1.]:
                        for direction in [-1., 1.]:
                            theta = spin*(a+direction*b)
                            eyes = xy(np.repeat(theta[None, :3, None], 2, axis=2))
                            answer = template(np.array([spin]), xy([0.]), xy(theta[3:]), eyes,
                                              late, np.array([3]))
                            self.assertEqual(answer[0], int((direction > 0) ^ (np.cos(theta[3]) < 0)))

    def test_stereo(self):
        h = np.broadcast_to(np.eye(3), (2, 2, 3, 3))
        im = np.zeros((2, 2, 120, 160), 'u1')
        im[:, :, 10, 20] = 130
        im[:, :, 40, 60] = 80
        feat = stereo(im, h)
        np.testing.assert_allclose(feat[..., 0], np.arctan2(3, 4))
        np.testing.assert_allclose(feat[..., 1:], 0., atol=1.e-14)
        im[1, 1] = 0
        with self.assertRaises(ValueError):
            stereo(im, h)
        self.assertAlmostEqual(float(fold(.2+3*np.pi)), .2)
        self.assertAlmostEqual(LAG, .1875*.021*np.pi/1.864)

    def test_regression(self):
        x = np.arange(24.).reshape(3, 2, 4)/40
        y = x[..., 1]
        got = estimate(x, y)
        want = np.linalg.lstsq(np.vstack([x.reshape(6, 4), np.eye(4)*np.sqrt(6.e-6)]),
                               np.r_[y.ravel(), np.zeros(4)], rcond=None)[0]
        np.testing.assert_allclose(got, want, atol=1.e-9)

    def test_covariance(self):
        p = SPEC['Joint']
        bad = np.array([0., 0., 1., 1.])
        a, b = covariances(p, 'Joint', bad)
        self.assertAlmostEqual((b-a)[2, 3], TAU2)
        self.assertAlmostEqual(a[0, 1], p['reference']-p['tilt'])
        self.assertEqual(len(covariances(p, 'Joint', bad[[0, 2, 3, 1]])), 1)
        np.testing.assert_allclose(np.diag(a), np.diag(covariances(p, 'NoRef', bad)[0]))
        for name in HEADS[1:]:
            for mat in covariances(signal(SPEC, name), name, bad[:2] if name == 'Solo' else bad):
                self.assertGreater(np.linalg.eigvalsh(mat).min(), 0.)

    def test_direction_reversal(self):
        x = np.random.default_rng(3).normal(0., .03, (4, 5, 4))
        signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
        signs = np.stack([signs, -signs], 1)
        for name in HEADS[1:]:
            p = signal(SPEC, name)
            a = score(name, p, x, signs, np.arange(4))
            b = score(name, p, -x, -signs, np.arange(4))
            np.testing.assert_allclose(a, -b)
            if name == 'Blind':
                np.testing.assert_array_equal(a[:, 0], a[:, 1])
        with self.assertRaises(ValueError):
            score('Joint', SPEC['Joint'], x, signs, np.arange(4)+1)

    def test_conservation(self):
        args = example()
        answers, delta = decisions(*args)
        np.testing.assert_array_equal(answers[:, -1, 0], [1, 0, 0, 1, 1])
        np.testing.assert_array_equal(answers[[1, 4], 1:], np.broadcast_to(
            args[6][[1, 4], None, None], (2, 8, 2)))
        np.testing.assert_array_equal(delta[[1, 4]], 0.)
        self.assertTrue((args[5][:, None, None] & (1 << answers)).all())
        args[3][:, 1] = args[3][:, 0]
        with self.assertRaises(ValueError):
            decisions(*args)

    def test_address(self):
        out = {'lookup':np.broadcast_to(np.arange(4), (2, len(ROWS), 4)),
               'key':np.arange(8).reshape(4, 2)}
        raw = {'polarity':np.broadcast_to(np.arange(11), (40, 11)),
               'entrance':np.full((40, 2, 2, 8), -1.),
               'planes':np.broadcast_to(np.arange(8)[:, None, None], (8, 2, 8))}
        for k in [0, 1]:
            origin, views, polar = optical(raw, out, k)
            self.assertEqual(views.shape, (len(ROWS), 2, 2, 8))
            np.testing.assert_array_equal(origin[0, :, 0], [6, 7] if k else [-1, -1])
            np.testing.assert_array_equal(views[0, :, :, 0], [[4*k, 4*k+1], [2, 3]])
            np.testing.assert_array_equal(polar[0], [9, 8] if k else [5, 6])

    def test_interface(self):
        q = Query(.375, 3, False, {'V':0})
        q.layer = 'Conflict'
        y = JointQuery(q, np.tile([0, 1], (9, 1)), np.zeros((8, 2)))
        for i in (1, 0):
            self.assertEqual(y.resolve(i)['forced']['Joint'], i)
        with self.assertRaises(ValueError):
            y.resolve(2)
        with self.assertRaises(ValueError):
            replay({'truth':1}, 0)
        with self.assertRaises(ValueError):
            JointObserver(np.stack([np.eye(3)]*2), 'unknown')

    def test_weighted_reply(self):
        n = len(ROWS)
        p = dict(clock=np.zeros((n, len(CLOCKS)), int), status=np.ones((n, 2), bool),
                 y=np.ones(n, int), pred=np.zeros((n, 2, 18, 2), 'i1'))
        out = dict(mask=np.full((n, 2), 3), joint=np.zeros((n, 2, 9, 2), 'i1'),
                   layer=np.full((n, 2), 2))
        out['joint'][:, :, -1, 1] = 1
        old = dict(loss=groups.group_sum(np.full((n, 6, 18), 20), CASE))
        join(old, p, out)
        np.testing.assert_array_equal(old['saved'][..., -1]*20, 19*old['loss'][..., V])
        np.testing.assert_array_equal(old['loss'][..., -1]*20, old['loss'][..., V])

    def test_paired(self):
        for z, v in [(2, 'better'), (-2, 'worse'), (0, 'unresolved')]:
            item = contrast(0, 'J', 'V', 'All', 'loss', np.full(72, z), 7200)
            self.assertEqual(item['verdict'], v)
            self.assertEqual(item['low20'], 72*z)
            self.assertEqual(item['p'], 2.**-71 if z else 1.)


if __name__ == '__main__':
    unittest.main()
