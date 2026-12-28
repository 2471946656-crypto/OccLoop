"""Engineering invariants, evaluated on seeds outside all study groups."""
from functools import lru_cache
import itertools
import unittest
import numpy as np

from b4514_bank import setup, integrate, sample_motion
from b4514_grid import unpack, pack
from b4514_evidence import measure
from b4515_bank import capture
from b4515_grid import LAWS, design, models, bits, masks
from b4515_packets import read, compose, score
from b4515_rank import METHODS, PRIMARY, TARGET, costs, infer
from b4515_score import by_law, comparison


@lru_cache(None)
def example(law):
    i = LAWS.index(law)
    seed = 8541671 + i
    slot = -1 if i < 2 else i - 1
    item = capture(seed, law, slot, design()['hom'])
    return {key: v if key in ('index', 'pixels') else np.asarray(v)[None] for key, v in item.items()}


class TimingCases(unittest.TestCase):
    def test_mask_counts(self):
        d = design()
        for law in LAWS:
            self.assertTrue(np.all(d[law + '_keep'].reshape(-1, 20).sum(1) == 18))
            p = bits(masks(law))
            self.assertTrue(np.all(p[:, :5] == 0))
            self.assertEqual((p.sum(1) == 1).sum(), 4)
            if law in 'TQ':
                np.testing.assert_array_equal(p[:, 5:], ~p[::-1, 5:])
            else:
                for b in d[law + '_slot'].reshape(-1, 20):
                    np.testing.assert_array_equal(np.bincount(b), [5] * 4)

    def test_flip_renders_opposite_shutter(self):
        for law in 'QL':
            f = example(law)
            seed = int(f['seed'][0])
            fields, sensed = sample_motion(seed, law, int(f['slot'][0]))
            command = fields['polarity'].copy()
            command[5:] *= -1
            h, _ = setup(seed, 2, True, design()['hom'])
            directed = integrate(seed, h, sensed, command, law == 'Q')[1]
            np.testing.assert_array_equal(unpack(f)[0, 1], directed)

    def test_raw_packet_equivalence(self):
        f = example('Q')
        image = unpack(f)[0]
        y = compose(read(f), f['width'], f['polarity'], masks('Q'))
        for k in range(16):
            raw = np.stack([image[(k >> (j - 5)) & 1 if j >= 5 else 0, 1, j] for j in range(9)])
            x = measure(**pack(raw[None]), hom=f['hom'])
            for name in x:
                np.testing.assert_array_equal(x[name][0], y[name][2*k + 1])
            np.testing.assert_array_equal(f['polarity'][0], y['polarity'][2*k + 1])

    def test_prevent_label_leakage(self):
        f = example('T')
        y = compose(read(f), f['width'], f['polarity'], np.array([7, 8]))
        with self.assertRaises(ValueError):
            infer(dict(**y, truth=np.ones(4)), *models())
        pred = infer(y, *models())
        for i in range(4):
            alone = infer({k: v[i:i+1] for k, v in y.items()}, *models())
            for name in ('mask', 'answers', 'routes', 'timing'):
                np.testing.assert_array_equal(pred[name][i], alone[name][0])

    def test_profile_is_five_hypotheses(self):
        rng = np.random.default_rng(971)
        a = rng.standard_normal((24, 4))
        b = rng.standard_normal((24, 4))
        omit = np.arange(24) % 3
        value, j = costs(a, b, omit, 0., 1.)
        signs = np.vstack([np.ones(4), 1 - 2 * np.eye(4)])
        loss = np.mean((a[:, None] * signs - b[:, None])**2, 2)
        np.testing.assert_allclose(value['profile'], loss.min(1))
        np.testing.assert_array_equal(j, loss.argmin(1))
        np.testing.assert_allclose(value['trim'], np.sort((a - b)**2, 1)[:, :3].mean(1))
        np.testing.assert_allclose(value['omitted_profile'],
                                   np.minimum(loss[:, 0], loss[np.arange(len(a)), omit + 1]))
        np.testing.assert_allclose(value['delete'], .75 * value['drop'])
        np.testing.assert_array_equal(costs(a * 0, b, omit, 0., 1.)[1], np.zeros(24))
        np.testing.assert_array_equal(costs(np.ones((24, 4)), -np.ones((24, 4)), omit, 0., 1.)[1],
                                      np.ones(24))

    def test_exact_group_tail(self):
        # Vary the number of error differences within a group, even with both signs.
        x = np.zeros((3, 8, len(METHODS)), bool)
        x[0, :2, METHODS.index(TARGET)] = True
        x[1, :3, METHODS.index(PRIMARY[0])] = True
        x[2, :, METHODS.index(PRIMARY[0])] = True
        result = comparison(dict(T=x, Q=x))[PRIMARY[0]]
        effect = np.array([-2, 3, 8] * 2)
        self.assertEqual(result['groups'], 6)
        self.assertEqual(result['n'], 48)
        self.assertEqual(int(result['tail']), sum(abs(effect @ signs) >= abs(effect.sum())
                         for signs in itertools.product([-1, 1], repeat=6)))

    def test_counterfactual_pairs(self):
        for law in LAWS:
            x = score(dict(example(law), keep=np.ones(1, bool)), law, *models())
            r, one = by_law(x, law)
            self.assertEqual(one.shape, (1, 8 if law in 'TQ' else 4, len(METHODS)))
            self.assertEqual(r['counts']['1']['n'], one.shape[1])
            self.assertEqual(r['safety']['lost_groups'], 0)
            if law in 'TQ':
                self.assertTrue(all(k == 6 for k in r['counts']['2']['errors'].values()))
                self.assertEqual(r['position']['same']['n'], 2)
                self.assertEqual(r['position']['other']['n'], 6)


if __name__ == '__main__':
    unittest.main()
