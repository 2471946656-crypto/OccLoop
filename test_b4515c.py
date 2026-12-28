"""Unrelated fixtures for the prospective B45.15c local-direction study."""
import itertools
from functools import lru_cache
import unittest
import numpy as np
from b4514_packets import paths
from b4515_bank import capture
from b4515_grid import LAWS, models, masks
from b4515_packets import read, compose
from b4515b_policy import policy as earlier, METHODS as PREV
from b4515c_grid import design
from b4515c_policy import policy, separation, anchor_cost, METHODS, ROUTES
from b4515c_potential import build, FIELDS
from b4515c_score import compare, paired, outcomes, mechanism


@lru_cache(None)
def fixture(law):
    i = LAWS.index(law)
    raw = capture(9958301 + i, law, -1 if i < 2 else i - 1, design()['hom'])
    camera = {k: v if k in ('index', 'pixels') else np.asarray(v)[None]
              for k, v in raw.items() if k in FIELDS}
    obs = compose(read(camera), camera['width'], camera['polarity'], masks(law))
    return camera, obs


class LocalTest(unittest.TestCase):
    def test_seed_lists(self):
        grid = design()
        for law in LAWS:
            self.assertEqual(grid[law + '_seed'].size, 640)
            self.assertTrue((grid[law + '_keep'].reshape(32, 20).sum(1) == 18).all())
            if law not in 'TQ':
                for a in grid[law + '_slot'].reshape(32, 20):
                    self.assertEqual(np.bincount(a).tolist(), [5]*4)

    def test_split_needs_all_paths(self):
        row = np.repeat(np.arange(6), 3)
        col = np.tile([0, 1, 2], 6)
        col[-2] = 4
        v = [1, -1, 1, 1, 1, 1, 0, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1]
        s = separation(row, col, np.array(v), 7)
        np.testing.assert_array_equal(s, [[1, -1], [1, 1], [0, -1], [0, 1],
                                          [-1, 1], [1, 0], [0, 0]])
        np.testing.assert_array_equal(np.prod(s, -1) == -1, [1, 0, 0, 0, 1, 0, 0])

    def test_unknown_sign_dp(self):
        g = np.random.default_rng(9958312)
        a, b = g.normal(size=(2, 80, 4))
        j = np.arange(len(a)) % 4
        ref = []
        for x, y, q in zip(a, b, j):
            ref.append(min(np.mean((x*np.array(s) - y)**2)
                           for s in itertools.product((-1, 1), repeat=4) if s[q] == 1))
        np.testing.assert_allclose(anchor_cost(a, b, j), ref, rtol=0, atol=1e-14)

    def test_shared_addresses_and_prior(self):
        args = models()
        for law in LAWS:
            camera, obs = fixture(law)
            hist = earlier(obs, *args)
            d = build(camera, masks(law), *args)
            flatten = lambda k: d[k].reshape(-1, *d[k].shape[3:])
            np.testing.assert_array_equal(flatten('address'), hist['address'][:, PREV.index('peak')])
            for name in ('peak', 'ignore', 'profile'):
                np.testing.assert_array_equal(flatten('potential')[:, METHODS.index(name)],
                                              hist['potential'][:, PREV.index(name)])
            for key in ('mask', 'cuts', 'available'):
                np.testing.assert_array_equal(flatten(key), hist[key])
            self.assertEqual(d['address'].ndim, 3)
            self.assertTrue(np.isin(d['potential'], [0, 1]).all())
            self.assertEqual(d['potential'].shape[-2], len(METHODS))
            self.assertEqual(d['routes'].shape[-2], len(ROUTES))
            np.testing.assert_array_equal(d['potential'][..., :len(ROUTES), :], d['routes'] % 2)
            with self.assertRaises(ValueError):
                policy(dict(obs, keep=True), *args)
            with self.assertRaises(ValueError):
                build(dict(camera, truth=False), masks(law), *args)

    def test_only_the_current_input(self):
        _, obs = fixture('Q')
        args = models()
        whole = policy(obs, *args)
        focus = paths(obs['center'])
        j, k = focus['row'], focus['col']
        values = focus['local'][np.arange(len(j)), whole['address'][j]]
        for i in (0, 3, 13, 21, 30):
            single = policy({key: v[i:i+1] for key, v in obs.items()}, *args)
            for key in ('address', 'potential', 'routes', 'signs', 'mask'):
                np.testing.assert_array_equal(single[key][0], whole[key][i])
            for exit_id in (0, 1):
                signs = set(np.sign(values[(j == i) & (k % 2 == exit_id)]))
                self.assertEqual(whole['signs'][i, exit_id], next(iter(signs)) if len(signs) == 1 else 0)

    def test_correct_fallback(self):
        for law in LAWS:
            camera, _ = fixture(law)
            data = build(camera, masks(law), *models())
            split = np.prod(data['signs'], -1) == -1
            a = data['reading'][..., 5:, -1]
            active = np.ptp(np.sign(a), -1) > 0
            out = {k: data['potential'][..., j, :] for j, k in enumerate(METHODS)}
            for key in ('split', 'local', 'peak', 'split_net', 'guard_dp'):
                np.testing.assert_array_equal(out[key][~active], out['ignore'][~active])
            for key in ('split', 'split_net'):
                np.testing.assert_array_equal(out[key][~split], out['guard_dp'][~split])
            np.testing.assert_array_equal(out['split'][split], out['local'][split])
            np.testing.assert_array_equal(out['split_net'][split], out['peak'][split])
            np.testing.assert_array_equal(out['direct'][active], out['guard_dp'][active])
            trial = dict(reply=np.zeros_like(data['address']), physical=np.ones_like(data['address']),
                         truth=np.zeros_like(data['address']), decisions=data['potential'])
            counts = mechanism(data, trial, np.ones(split.shape[:2], bool))
            self.assertEqual(counts['active_split']['n'], int((active & split).sum()))
            self.assertEqual(counts['all']['n'], split.size)

    def test_expected_errors_and_exact_tail(self):
        g = np.random.default_rng(9958320)
        e = g.random((8, 5, len(METHODS), 2)) < .35
        result = paired([e], 'peak', 0)
        raw = (e[:, :, 1].astype(int) - e[:, :, 0]).sum(1) @ [19, 1]
        delta = raw[raw != 0]
        brute = sum(abs(delta @ signs) >= abs(delta.sum())
                    for signs in itertools.product((-1, 1), repeat=len(delta)))
        self.assertEqual(int(result['tail']), brute)
        self.assertEqual(result['corrected20']-result['added20'], int(raw.sum()))
        self.assertEqual(outcomes(e)['methods']['split']['units20'], result['target20'])
        identical = paired([np.zeros_like(e)], 'peak', 2)
        self.assertFalse(identical['passed'])
        self.assertEqual(float(identical['p']), 1.)

    def test_boundary(self):
        clean = np.zeros((10, 5, len(METHODS), 2), dtype=bool)
        clean[0, 0, 0, 1] = True
        self.assertTrue(compare(clean, 'peak')[0]['within_limit'])
        clean[0, 1, 0, 1] = True
        self.assertFalse(compare(clean, 'peak')[0]['within_limit'])


if __name__ == '__main__':
    unittest.main()
