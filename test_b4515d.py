"""B45.15d preflight with isolated cameras and artificial outcomes only."""
from functools import lru_cache
import itertools
import json
import unittest
import numpy as np
from b4515_bank import capture
from b4515_grid import models, masks
from b4515c_potential import build, FIELDS
from b4515d_bank import checked, SPLITS, N
from b4515d_policy import FEATURES, METHODS, inputs, features, ends, infer, sigmoid
from b4515d_fit import mass, supervision, estimate, logistic
from b4515d_score import (select, weighted, summarize, law_data,
                          by_law, sign_test, contrast)


@lru_cache(None)
def packet(law):
    j = SPLITS['test'].index(law)
    raw = capture(9969401+j, law, -1 if law in 'TQ' else j-1, checked()['hom'])
    f = {k: v if k in ('index', 'pixels') else np.asarray(v)[None] for k, v in raw.items() if k in FIELDS}
    return build(f, masks(law), *models())


@lru_cache(None)
def artificial_model():
    g = np.random.default_rng(9969410)
    x = g.normal(size=(300, len(FEATURES)))
    return estimate([(x, g.choice([.05,.95], size=300), g.integers(2, size=300).astype(float),
                      np.ones(300))])


def dummy(d, law):
    # Artificial opposite truths, used for arithmetic checks only.
    b = d['mask']
    bit = (masks(law)[None, :, None] >> d['address']) & 1
    t = np.zeros_like(b)
    t[:, :, 1:] = 1
    return dict(reply=bit, truth=t, keep=np.ones(len(t), bool), bad_input=np.zeros_like(b, bool),
                true_paths=np.zeros_like(d['cuts'], bool), max_error=np.zeros_like(b, float))


class ForecastTest(unittest.TestCase):
    def test_design(self):
        d = checked()
        for part, laws in SPLITS.items():
            for k in laws:
                keep = d[f'{part}_{k}_keep']
                self.assertEqual(len(keep), N[part])
                self.assertTrue((keep.reshape(-1, 20).sum(1) == (20 if part == 'fit' else 18)).all())
                m = masks(k)
                w = 2 if k in 'TQ' else 1
                v = mass(m, w)
                count = [int(c).bit_count() for c in m]
                weights = np.bincount(count, v*w)
                np.testing.assert_array_equal(weights, [24,24,24,0,0] if w == 2 else [36,36])

    def test_no_metadata(self):
        f = inputs(packet('T'))
        for key in ('truth', 'seed', 'keep', 'family', 'reply', 'executed', 'mask', 'target'):
            with self.assertRaises(ValueError):
                infer({**f, key: True}, artificial_model())

    def test_flip_invariance(self):
        f = inputs(packet('Q'))
        other = dict(f, potential=1-f['potential'], signs=f['signs'][..., ::-1],
                     cuts=f['cuts'][..., np.arange(24)^1])
        np.testing.assert_array_equal(features(f)[0], features(other)[0])
        g = infer(f, artificial_model())
        np.testing.assert_array_equal(g['gated'], 1-infer(other, artificial_model())['gated'])

    def test_same_packet(self):
        d = packet('Q')
        f = inputs(d)
        batch = infer(f, artificial_model())
        for key, values in batch.items():
            np.testing.assert_array_equal(values, values[:, ::-1, ::-1])
        for m in (0, 3, 8, 13):
            single = infer({k: v[:, m:m+1, :1] for k, v in f.items()}, artificial_model())
            for key, values in single.items():
                np.testing.assert_allclose(values, batch[key][:, m:m+1, :1], rtol=0, atol=1e-14)

    def test_observation_relevance(self):
        for name in SPLITS['test']:
            d = packet(name)
            result = infer(inputs(d), artificial_model())
            prior, anchor, change = ends(d['potential'])
            np.testing.assert_allclose(result['forecast'].sum(-1), 1., atol=1e-14)
            self.assertFalse(result['admit'][~change].any())
            for j in range(5):
                a = result['admit'][..., j]
                expected = np.where(a[..., None], anchor, prior[..., None])
                np.testing.assert_array_equal(expected, result['gated'][..., j, :])
            np.testing.assert_array_equal(result['admit'][..., 0],
                result['forecast'][..., 0, 0] > result['forecast'][..., 0, 1])

    def test_supervision(self):
        d = packet('T')
        y = dummy(d, 'T')
        b, anchor, enabled = ends(d['potential'])
        x, p, c, w = supervision(d, y, masks('T'))
        weights = np.broadcast_to(mass(masks('T'), 2)[None, :, None], enabled.shape)
        ix = enabled & (weights > 0)
        indexed = y['reply'][ix]
        move = anchor[ix] != b[ix, None]
        v = np.where(indexed, .95, .05)
        expected = (1-v)*move[:, 0] + v*move[:, 1]
        np.testing.assert_allclose(p, expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(w, weights[ix])
        np.testing.assert_array_equal(c, y['truth'][ix] != b[ix])
        self.assertEqual(x.shape, (len(p), len(FEATURES)))

    def test_ridge(self):
        z = np.zeros((4, 3))
        y = np.array([0., 0., .25, .5])
        w = np.array([1., 1., 1., 3.])
        a = logistic(z, y, w)
        self.assertAlmostEqual(float(sigmoid(a['coef'][0])), float(w @ y/w.sum()), places=8)
        self.assertTrue(a['gradient'] < 1e-8)
        self.assertEqual(len(artificial_model()['fits']['gate']['correct']['coef']), 36)

    def test_sign_tail(self):
        for d in ([0, 0], [0, 1, 1, -5], [2, 1, 1, 9, 5], [-1, -1, 1, -4]):
            s = np.sign(d)
            k = s[s != 0]
            n = sum(abs(sum(i)) >= abs(k.sum()) for i in itertools.product((-1, 1), repeat=len(k)))
            r = sign_test(s)
            self.assertEqual(int(r['tail']), n)

    def test_grouped_accounting(self):
        blocks = {}
        for law in SPLITS['test']:
            d = dict(packet(law))
            d.update(infer(inputs(d), artificial_model()))
            y = dummy(d, law)
            y['decisions'] = select(d, y)
            rows = law_data(d, y, masks(law))
            blocks[law] = weighted(rows)
            result = summarize(blocks[law])
            self.assertEqual(result['mass'], 72)
            for j, method in enumerate(METHODS):
                loss = rows['e'][..., j, :]
                number = int((rows['mass']*(19*loss[..., 0]+loss[..., 1])).sum())
                self.assertEqual(result['methods'][method]['units20'], number)
            ref = rows['e'][..., METHODS.index('ignore'), :]
            accept = rows['e'][..., METHODS.index('responsive'), :]
            predicted = rows['prob'][..., 0, :]
            brier = 0.
            for i, prob in enumerate((.95, .05)):
                hit = np.stack((ref[..., i] & ~accept[..., i], ~ref[..., i] & accept[..., i],
                                ref[..., i] == accept[..., i]), -1)
                brier += prob*float((rows['mass']*((hit-predicted)**2).sum(-1)).sum())/72
            self.assertAlmostEqual(brier, result['forecasts']['gate']['brier'])
            json.dumps(by_law(d, y, rows), allow_nan=False)
        stat = contrast(blocks, 'ignore', 0)
        self.assertEqual(stat['ties'] + stat['wins'] + stat['losses'], 2)


if __name__ == '__main__':
    unittest.main()
