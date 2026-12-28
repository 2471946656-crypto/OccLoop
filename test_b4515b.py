"""Pre-test invariants for B45.15b. No study images or trial scores."""
import unittest
from functools import lru_cache
import numpy as np
from b4515_bank import capture
from b4515_packets import read, compose
from b4515b_grid import design, models, LAWS, masks
from b4515b_policy import answer, policy, addresses, METHODS, TARGET
from b4515b_score import guard, metric, contrast
from b4515b_potential import compute, FIELDS


@lru_cache(None)
def fixture(law):
    i = LAWS.index(law)
    f = capture(9857011 + i, law, -1 if i < 2 else i - 1, design()['hom'])
    return {name: value if name in ('index', 'pixels') else np.asarray(value)[None]
            for name, value in f.items() if name in FIELDS}


class Readback(unittest.TestCase):
    def test_geometry_and_ids(self):
        d = design()
        for law in LAWS:
            self.assertTrue(np.all(d[law + '_keep'].reshape(-1, 20).sum(1) == 18))
            self.assertTrue(np.all(d[law + '_seed'] > 1400000000))
            if law not in 'TQ':
                for block in d[law + '_slot'].reshape(-1, 20):
                    self.assertEqual(np.bincount(block).tolist(), [5]*4)

    def test_response_materialization(self):
        table = dict(address=np.zeros((1, 2), int), potential=np.array([[[1, 0], [0, 1]]]))
        np.testing.assert_array_equal(answer(table, [[0, 1]]), [[1, 1]])
        with self.assertRaises(ValueError):
            answer(table, [[0, 1, 1]])
        with self.assertRaises(ValueError):
            answer(table, [[2, 0]])

    def test_no_true_execution_as_input(self):
        f = fixture('T')
        with self.assertRaises(ValueError):
            compute(dict(f, actual=0), masks('T'), *models())
        obs = compose(read(f), f['width'], f['polarity'], np.array([3, 12]))
        with self.assertRaises(ValueError):
            policy(dict(obs, reply=0), *models())
        batch = policy(obs, *models())
        for i in range(4):
            solo = policy({k:v[i:i+1] for k,v in obs.items()}, *models())
            for key in ('address', 'potential', 'routes', 'mask'):
                np.testing.assert_array_equal(batch[key][i], solo[key][0])

    def test_complement_and_fixed_controls(self):
        for law in LAWS:
            m = masks(law)
            packet = compute(fixture(law), m, *models())
            self.assertEqual(packet['potential'].shape, (1, len(m), 2 if law in 'TQ' else 1, len(METHODS), 2))
            for i in range(4):
                self.assertTrue((packet['address'][..., 2+i] == i).all())
            self.assertTrue(np.isin(packet['address'], np.arange(4)).all())
            p = packet['potential']
            for name in ('sham', 'ignore', 'profile'):
                j = METHODS.index(name)
                np.testing.assert_array_equal(p[..., j, 0], p[..., j, 1])
            j, k = METHODS.index('ignore'), METHODS.index('repair')
            np.testing.assert_array_equal(p[..., j, 0], p[..., k, 0])
            self.assertTrue(np.array_equal(p[..., j, :], p[..., METHODS.index('sham'), :]))
            if law in 'TQ':
                bit = (m[None, :, None, None] >> packet['address']) & 1
                self.assertTrue(np.all(bit + bit[:, ::-1, ::-1] == 1))
                np.testing.assert_array_equal(p, p[:, ::-1, ::-1])

    def test_score_when_responding_versus_ignoring(self):
        block = np.zeros((12, len(METHODS), 2), bool)
        block[:, :, 1] = True
        first = METHODS.index(TARGET)
        base = METHODS.index('ignore')
        block[:6, base] = True
        block[6:, base] = False
        scored = metric(block)
        self.assertEqual(scored['methods']['ignore']['units20'], 120)
        self.assertEqual(scored['methods'][TARGET]['units20'], 12)
        self.assertEqual(scored['methods'][TARGET]['error_percent'], [0, 1, 5, 10, 25, 50])
        self.assertEqual(guard(block)['extra_points'], -45.)
        result = contrast(np.tile(block, (2, 5, 1, 1, 1)))['ignore']
        self.assertEqual(result['honest_net'], 60)
        self.assertEqual(result['delta_points'], 45.)
        self.assertEqual(float(result['p']), 2/1024)

    def test_address_dispersion(self):
        v = np.zeros((2, 9, 9))
        v[:, 5:, -1] = [1.6, 1.3, -1.3, .9]
        v[:, 5, :8] = [-1., 1.] * 4
        _, selected = addresses(v)
        self.assertEqual(selected['fit'].tolist(), [1, 1])
        self.assertEqual(selected['peak'].tolist(), [0, 0])


if __name__ == '__main__':
    unittest.main()
