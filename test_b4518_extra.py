"""Supplemental B45.18 consumer, exposure and geometry checks, free of test selection."""
import csv
import json
import unittest
import numpy as np
from b4518_core import (ROOT, TIMES, SLOTS, BRIDGE, STATIC, check, digest, same, load,
                        design_ids)
from b4518_challenge import independent_template, SLOTS as PAIR
from b4518_countercheck import literal
from b4518_probe import design, varied, ORIGINAL, template, PLAN, rotated
from b4518_runtime import program


class ExtraPanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.grid = check()

    def test_no_overlap(self):
        f = design()
        self.assertEqual(digest(ROOT/'probe.md'), PLAN)
        self.assertEqual(f['keep'].sum(), 360)
        same(f['keep'].reshape(-1, 20).sum(1), np.full(20, 18))
        for key in ('fit', 'dev', 'test'):
            self.assertFalse(set(design_ids(key)[0]) & set(f['seed']))
        self.assertEqual(set(f['amplitude']), {-.10, .10})

    def test_motion(self):
        # Use only pre-existing development seeds for software tests.
        for seed in self.grid['dev_seed'][:4]:
            for law in ('F', 'D', 'FT', 'DT'):
                normal, a = ORIGINAL(int(seed), law, self.grid['hom'])
                shift, b = varied(int(seed), law, self.grid['hom'])
                for k in ('hom', 'parameters', 'jitter', 'width', 'polarity', 'ghosts'):
                    same(normal[k], shift[k])
                same(normal['actual'][:, :5], shift['actual'][:, :5])
                same(normal['actual'][:, [7, 10]], shift['actual'][:, [7, 10]])
                same(a[2], b[2])
                same(a[:, [2, 5]], b[:, [2, 5]])
                expected = [3, 4] if law[0] == 'F' else [0, 1]
                same(np.flatnonzero((a[0] != b[0]).any((1, 2, 3))), expected)
                np.testing.assert_allclose(a.mean(-2), b.mean(-2), atol=2.e-16, rtol=0)
                diameter = np.linalg.norm(b[..., 0, :]-b[..., 1, :], axis=-1)
                np.testing.assert_allclose(diameter, 2*normal['parameters'][0], atol=2.e-16, rtol=0)
                axis = b[..., 1, :]-b[..., 0, :]
                angle = np.unwrap(np.arctan2(axis[..., 1], axis[..., 0]), axis=-1)
                speed = abs(np.diff(angle, axis=-1))/.021*8
                self.assertLess(speed.max(), 1.70)

    def test_neutral_times(self):
        x = np.random.default_rng(84).normal(size=(4, 3, 2, 2))
        same(rotated(x, np.zeros((4, 3))), x)
        np.testing.assert_allclose(rotated(x, np.full((4, 3), np.pi)), x[:, :, ::-1],
                                   atol=2.e-15, rtol=0)

    def test_independent_templates(self):
        same(SLOTS[BRIDGE], PAIR)
        for i, row in enumerate(PAIR):
            for law in ('F', 'D'):
                q = [varied(int(s), law, self.grid['hom'])[0] for s in self.grid['dev_seed'][:5]]
                y = np.concatenate([a['actual'][:, row] for a in q])
                z = np.stack([s['parameters'][2:5] for s in q]).repeat(2, axis=0)
                z[:, -1] *= z[:, 0]
                for mask in (1, 2, 3):
                    v = np.full(len(y), mask)
                    a, x = template(z, y, TIMES[row], v)
                    b, u, _ = independent_template(y, i, v)
                    c, w, _ = literal(y, v, TIMES[row])
                    same(a[:, 0], b)
                    same(a, c)
                    np.testing.assert_allclose(x, u, atol=1.e-12, rtol=0)
                    np.testing.assert_allclose(x, w, atol=1.e-12, rtol=0)


@unittest.skipUnless((ROOT/'example_034.npz').exists(), 'Need a development sequence')
class Consumer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = program()

    def test_sixth_trigger(self):
        for label in ('014', '034'):
            f = load(ROOT/f'example_{label}.npz')
            self.assertEqual(set(f), {'gray', 'width', 'polarity', 'times', 'hom'})
            s = self.m.Stream(f['hom'])
            self.assertEqual(s.state_bytes, 1032)
            for k in range(9):
                v = f['gray'][k].copy()
                args = f['width'][k], f['polarity'][k], f['times'][k]
                self.assertEqual(s.expected_seconds, args[-1])
                if k == 6:
                    with self.assertRaises(ValueError):
                        s.push(v, args[0], args[1], 1.)
                    with self.assertRaises(ValueError):
                        s.push(np.zeros_like(v), *args)
                    self.assertEqual(s.expected_seconds, args[-1])
                value = s.push(v, *args)
                v.fill(0)  # no retained input reference
                if k == 5:
                    self.assertEqual(value['clock'], label)
                    same(value['remaining_seconds'], f['times'][6:])
                elif k < 8:
                    self.assertIsNone(value)
            self.assertIsNone(s.expected_seconds)
            self.assertEqual(value.resolve(0)['forced_H'], value.resolve(1)['forced_H'])
            self.assertTrue(value.value in value.candidates)
            with self.assertRaises(ValueError):
                value.resolve(-1)
            with self.assertRaises(RuntimeError):
                s.push(np.zeros_like(v), *args)

    def test_bad_calibration(self):
        for x in (np.ones((3, 3)), np.zeros((2, 3, 3)), np.full((2, 3, 3), np.nan)):
            with self.assertRaises(ValueError):
                self.m.Stream(x)

    def test_performance_table(self):
        data = json.loads((ROOT/'runtime.json').read_bytes())
        with (ROOT/'runtime.csv').open(encoding='utf8', newline='') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(r['group']) for r in rows], list(range(240)))
        self.assertEqual(digest(ROOT/'runtime.csv'), data['runtime_sha256'])
        for k, v in data['source_sha256'].items():
            self.assertEqual(digest(ROOT/k), v)
        shots = np.array([[int(row[f't{k}_ns']) for k in range(9)] for row in rows])
        for key, values in [('entry', shots[:, 4]), ('choice', shots[:, 5]), ('final', shots[:, 8]),
                            ('total', shots.sum(1))]:
            self.assertAlmostEqual(float(np.median(values))/1.e6, data['timings'][key]['median_ms'])
            self.assertAlmostEqual(float(np.sort(values)[227])/1.e6, data['timings'][key]['p95_ms'])
        self.assertEqual(int((shots[:, 5] > 354000000).sum()), data['over_shortest_gap'])


if __name__ == '__main__':
    unittest.main()
