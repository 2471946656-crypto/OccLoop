"""Counterexamples and camera boundaries. Always use development data for execution tests."""
import json
import unittest
import numpy as np
from b4514_grid import unpack
from b4518_core import (ROOT, SLOTS, SIZE, TIMES, STATIC, BRIDGE, EVENT, READERS, LAWS,
                        design_ids, check, scene, path, load, feed, roster, same, require)
from b4518_live import Observer, checked
from b4518_read import features, answers
from b4518_score import compare, contrast
from b4518_schedule import clock_features, clocks


class Protocol(unittest.TestCase):
    def test_seeds(self):
        check()
        sets = []
        for split, n in zip(['fit', 'dev', 'test'], [480, 240, 960], strict=True):
            s, release, flip = design_ids(split)
            self.assertEqual(len(set(s)), n)
            self.assertTrue(np.isin(flip, [1, 2, 3, 4]).all())
            self.assertEqual(int(release.sum()), 9*n//10)
            self.assertTrue(all(set(s).isdisjoint(a) for a in sets))
            sets.append(set(s))

    def test_times(self):
        self.assertEqual(len(set(STATIC)), 10)
        for row in SLOTS:
            self.assertEqual(len(set(row)), 9)
            self.assertTrue((np.diff(TIMES[row]) > 0).all())
            same(TIMES[row[:5]], [-1, -.75, -.50, -.25, 0])
            self.assertEqual(TIMES[row[-1]], 2.)
        same(TIMES[SLOTS[BRIDGE, 5]], [.375, .375])
        same(TIMES[SLOTS[BRIDGE, 6]], [.75, 1.25])

    def test_lower_bound_by_enumeration(self):
        values = []
        for label in STATIC:
            chosen = set(map(int, label))
            rates = [not ((phase-{j}) & chosen) for j in [0, 1, 3, 4]
                     for phase in [{0, 1}, {3, 4}]]
            values.append(sum(rates)/len(rates))
        self.assertEqual(min(values), .125)
        self.assertEqual(values.count(.125), 4)

    def test_trigger_independent_of_slate(self):
        link = np.arange(SIZE*2*2*6*6).reshape(SIZE, 2, 2, 6, 6)
        i, r, m, e, w = roster()
        flip = np.arange(SIZE) % 4+1
        for row in SLOTS:
            key = feed(link, flip, i, r, m, e, w, row)
            for k, slot in enumerate(row[5:]):
                branch = key[:, k]//6 % 6
                same(key[:, k]//36 % 2, (m == 1) & (flip[i] == k+1))
                same(key[:, k] % 6, np.full(len(i), slot-5))
                same(branch[e == 8], 4+w[e == 8])
                same(branch[e < 8] >= 2, EVENT[e[e < 8]] == slot-5)

    def test_feature_signs(self):
        rng = np.random.default_rng(45)
        s, p, g = rng.normal(size=(4, 3)), rng.normal(size=(4, 9, 2, 2)), rng.normal(size=(4, 9, 9))
        t = TIMES[SLOTS[3]]
        x, a = features(s, p, g, t)
        q = p.copy()
        q[:, 8] = p[:, 8, ::-1]
        y, b = features(s, q, g, t)
        np.testing.assert_allclose(x, y, atol=1.e-12)
        same(a, b ^ 1)
        base = clock_features(s, p[:, 4], p[:, 5])
        alt = clock_features(s, p[:, 4, ::-1], p[:, 5])
        np.testing.assert_allclose(base, alt, atol=1.e-12)

    def test_paired_count(self):
        best = {tag:dict.fromkeys(READERS, '014') for tag in ('R', 'M')}
        table = compare(best)
        self.assertEqual([r['index'] for r in table], list(range(68)))
        self.assertEqual(table[24]['against'], 'H')
        self.assertTrue(table[24]['development'])
        self.assertEqual(table[28]['reader'], 'B')
        self.assertEqual(table[34]['arm'], 'M')
        self.assertEqual(table[-1]['reference'], 'Rule')

    def test_no_signal(self):
        row = contrast(np.zeros(864, 'i4'), 0, 64)
        self.assertEqual(row['p'], 1.)
        self.assertEqual(row['verdict'], 'unresolved')
        self.assertEqual(row['ties'], 864)

    def test_reject_privileged(self):
        packet = dict(gray=np.zeros((6, 2, 120, 160), 'u1'), times=TIMES[:6],
                      hom=np.stack([np.eye(3)]*2), width=np.full(6, .021), polarity=np.ones(6))
        checked(packet, 6)
        for key in ['seed', 'keep', 'flip', 'actual', 'status', 'law', 'ghosts', 'choice']:
            with self.assertRaises(ValueError):
                checked({**packet, key:0}, 6)
        with self.assertRaises(ValueError):
            checked(dict(packet, times=TIMES[[0, 1, 2, 3, 4, 6]]), 6)
        with self.assertRaises(ValueError):
            checked(packet, 9)


@unittest.skipUnless((ROOT/'model.json').exists(), 'Requires fitted model')
class Fitted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((ROOT/'model.json').read_bytes())

    def test_clock_history(self):
        x = np.zeros((3, 10))
        x[1, 3:] = 2.
        x[2, 3:] = -3.
        choice, _ = clocks(x, self.model['timing'])
        # The four five-shot controls cannot change when the sixth pair changes.
        same(choice[:, [0, 1, 2, 4]], np.tile(choice[0, [0, 1, 2, 4]], (3, 1)))

    def test_retention(self):
        x = np.zeros((2, 38))
        y, _ = answers(x, np.array([1, 0]), np.array([1, 2]), self.model['reader'])
        same(y, np.array([np.zeros((2, 2)), np.ones((2, 2))]))
        with self.assertRaises(AssertionError):
            answers(x, np.array([1, 0]), np.array([0, 3]), self.model['reader'])

    def test_training_size(self):
        self.assertEqual(self.model['reader']['examples'], 1228800)
        self.assertEqual(self.model['reader']['parameters'], 1281)
        self.assertEqual(self.model['timing']['examples'], 122880)
        self.assertTrue(0 < self.model['timing']['pivotal'] < 122880)


@unittest.skipUnless(path('dev', 'DT', 5, 'out').exists(), 'Requires complete development set')
class Replay(unittest.TestCase):
    def test_camera_only(self):
        live = Observer()
        seen = set()
        for law in LAWS:
            raw, out = scene('dev', law, 0), load(path('dev', law, 0, 'out'))
            images = unpack(raw)
            for rig, event in enumerate([0, 7]):
                i, r, m, w = (5, rig, rig, 1-rig)
                selection = i, r, m, event, w
                k = out['clock'][selection][-1]
                ids = feed(raw['link'], raw['flip'], *(np.array([v]) for v in selection), SLOTS[k])[0]
                first = np.concatenate([raw['white'][i], raw['entry'][i, r:r+1]])
                all_images = np.concatenate([first, images[ids]])
                def packet(n):
                    idx = SLOTS[k, :n]
                    return dict(gray=all_images[:n].copy(), hom=raw['hom'][i], times=TIMES[idx],
                                width=raw['width'][i, idx], polarity=raw['polarity'][i, idx])
                self.assertEqual(live.choose(packet(6))['clock'], STATIC[k])
                seen.add(STATIC[k])
                item = live.recover(packet(9))
                expected = out['policies'][selection][k]
                same(np.stack([item['conditional'][name] for name in READERS]), expected)
                mask = sum(1 << a for a in item['retained'])
                self.assertEqual(mask, out['mask'][selection][k])
                self.assertEqual(item['query_seconds'], TIMES[SLOTS[k, 5+out['address'][selection][k]]])
                wrong = packet(9)
                wrong['times'][6] = 1.
                with self.assertRaises(ValueError):
                    live.recover(wrong)
        self.assertEqual(seen, {'014', '034'})

    def test_development_choices(self):
        if (ROOT/'develop.json').exists():
            spec = json.loads((ROOT/'develop.json').read_bytes())
            for arm, row in spec['data'].items():
                for j, reader in enumerate(READERS):
                    i = np.asarray(row['error20'])[:16, j].argmin()
                    self.assertEqual(spec['best'][arm][reader], row['clocks'][i])


if __name__ == '__main__':
    unittest.main()
