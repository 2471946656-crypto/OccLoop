"""B45.18 one-parameter interval clock. Uses synthetic features or old development only."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import numpy as np

from b45.timing import stable
from b4518_core import ROOT, LAWS, check, scene, same
from b4518i_check import extrema, recount, optical, load_models
import b4518i_design as run
from b4518i_score import evaluate_all


def score(state, d):
    m, f, speed = state.T
    log = np.log1p(100*d)
    features = np.column_stack((m, f, abs(speed), d, log, np.minimum(d, .1), d < .025,
                                d < .05, m*log, f*log))
    w = stable.stream.net['C']
    return (features-w['mean'])/w['scale']@w['weights']+w['bias']


class Interval(unittest.TestCase):
    def setUp(self):
        self.fitted = stable.stream.net['C']
        self.rng = np.random.default_rng(451814)

    def test_point_and_sides(self):
        edges = np.array([.025, .05, .1])
        d = np.r_[0., np.nextafter(edges, 0.), edges, np.nextafter(edges, 1.), np.pi/2]
        z = self.rng.normal(size=(len(d), 3))
        two = stable.interval(z, d, self.fitted, 0.)
        np.testing.assert_allclose(two, np.column_stack([score(z, d)]*2), rtol=0., atol=1.e-12)

    def test_jump_at_lower_edge(self):
        p = dict(bias=0., weights=[0.]*10, scale=[1.]*10, mean=[0.]*10)
        p['weights'][7] = 1.
        x = np.array([.05, np.nextafter(.075, 1.), .09, .025])
        out = stable.interval(np.ones((4, 3)), x, p, .025)
        same(out, [[0., 1.], [0., 0.], [0., 0.], [0., 1.]])

    def test_stationary_point(self):
        p = dict(bias=0., weights=[0.]*10, scale=[1.]*10, mean=[0.]*10)
        p['weights'][3:5] = [-1., .21]
        out = stable.interval(np.ones((1, 3)), np.array([.22]), p)
        self.assertAlmostEqual(out[0, 1], -.20+.21*np.log(21.), places=13)
        p['weights'][3:5] = [1., -.21]
        q = stable.interval(np.ones((1, 3)), np.array([.22]), p)
        np.testing.assert_allclose(out, -q[:, ::-1], atol=1.e-12)

    def test_independent_limits(self):
        d = np.r_[self.rng.uniform(0, np.pi/2, 4000), .15, .175, .225, 0., np.pi/2]
        z = self.rng.normal(0, 3., size=(len(d), 3))
        vote, back, limits = stable.decide(z, d)
        alt = extrema(z, d, self.fitted)
        np.testing.assert_allclose(limits, alt, rtol=0., atol=1.e-11)
        same(vote[back], z[back, 0] >= 0)
        for v in np.linspace(-.125, .125, 47):
            x = abs((d+v+np.pi/2) % np.pi-np.pi/2)
            y = score(z, x)
            self.assertTrue((y >= limits[:, 0]-1.e-10).all())
            self.assertTrue((y <= limits[:, 1]+1.e-10).all())
            same(vote[~back], y[~back] >= 0.)

    def test_invalid_observations(self):
        for x in [-.1, np.pi, np.nan]:
            with self.assertRaises(ValueError):
                stable.decide(np.ones((1, 3)), np.array([x]))
        with self.assertRaises(ValueError):
            stable.decide(np.array([[1., np.inf, 1.]]), np.array([.2]))
        with self.assertRaises(ValueError):
            stable.residual(np.zeros((2, 3)), np.zeros((2, 2, 2)), np.zeros((2, 3, 2)))

    def test_unordered(self):
        x, y = self.rng.normal(size=(2, 20, 2, 2))
        z = self.rng.normal(size=(20, 3))
        d = stable.residual(z, x, y)
        for a, b in [(x[:, ::-1], y), (x, y[:, ::-1]), (x[:, ::-1], y[:, ::-1])]:
            np.testing.assert_allclose(stable.residual(z, a, b), d, rtol=0., atol=1.e-13)


class Camera(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = check()

    def test_same_endpoints(self):
        for seed in self.grid['dev_seed'][:4]:
            for law in LAWS:
                n, x = run.prior.ORIGINAL(int(seed), law, self.grid['hom'])
                q, y = run.geometry(int(seed), law, self.grid['hom'])
                same(n['actual'][:, [0, 1, 2, 3, 4, 7, 10]], q['actual'][:, [0, 1, 2, 3, 4, 7, 10]])
                same(x[2], y[2])
                same(x[:, [2, 5]], y[:, [2, 5]])
                self.assertGreater(float(np.max(abs(y[0]-x[0]))), .001)
                np.testing.assert_allclose(x.mean(axis=3), y.mean(axis=3), rtol=0., atol=1.e-15)
                np.testing.assert_allclose(np.linalg.norm(x[..., 1, :]-x[..., 0, :], axis=-1),
                                           np.linalg.norm(y[..., 1, :]-y[..., 0, :], axis=-1), atol=1.e-14)

    def test_only_six_pairs(self):
        for source in ['014', '034']:
            with np.load(ROOT/f'example_{source}.npz', allow_pickle=False) as f:
                obs = stable.Stream(f['hom'])
                for j in range(6):
                    event = obs.push(f['gray'][j], f['width'][j], f['polarity'][j], f['times'][j])
                self.assertEqual(event['original_clock'], source)
                sec = event['remaining_seconds'][0]
                self.assertEqual(sec, obs.expected_seconds)
                with self.assertRaises(ValueError):
                    obs.push(f['gray'][6], .021, 1., 2.-sec)
                self.assertEqual(sec, obs.expected_seconds)

    def test_rollback(self):
        with np.load(ROOT/'example_014.npz', allow_pickle=False) as f:
            obs = stable.Stream(f['hom'])
            for j in range(5):
                obs.push(f['gray'][j], f['width'][j], f['polarity'][j], f['times'][j])
            with patch.object(stable, 'decide', side_effect=ArithmeticError('deliberate')):
                with self.assertRaises(ArithmeticError):
                    obs.push(f['gray'][5], f['width'][5], f['polarity'][5], f['times'][5])
            self.assertEqual(obs.expected_seconds, .375)
            item = obs.push(f['gray'][5], f['width'][5], f['polarity'][5], f['times'][5])
            self.assertEqual(item['original_clock'], '014')


def rehearse():
    """Optional whole-shard development rehearsal, without measuring validation performance."""
    grid, old = check(), load_models()
    engine, weights = run.prior.api(), run.prior.params()
    spec = json.loads((ROOT/'model.json').read_bytes())
    for law in ('D', 'FT'):
        n = scene('dev', law, 0)
        part = {k:n[k] for k in ('seed', 'flip', 'keep')}
        part['profile'] = np.stack([run.profile(i) for i in n['seed']])
        n['profile'] = part['profile']
        with patch.object(run.camera, 'geometry', run.geometry):
            q = run.camera.render(part, law, grid)
        counts = Counter()
        optical(n, q, law, grid, counts)
        for raw in (n, q):
            signal = run.schedule.measure_all(raw, weights[-1][0]['meter'], engine)
            pred = run.prior.predict(raw, signal, weights, spec)
            pred.update(run.supplemental(raw, signal))
            first, guard, _ = evaluate_all(raw, pred, Counter())
            assert not guard['failed'].any()
            alt = recount(raw, pred, law, spec, old, counts)
            for k, v in first.items():
                for j in range(2):
                    same(v[:, :, :, 4*j:4*j+4].sum((1, 2, 3)), alt[k][j])
        print('REHEARSAL', law, counts['packets'], 'packets', flush=True)


if __name__ == '__main__':
    unittest.main()
