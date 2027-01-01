"""B45.19e pre-validation invariants and boundary tests. No held-out image loads."""
import inspect
import math
import unittest
import numpy as np
from b4518_core import same
from b4519e_design import model, CLOCKS, HEADS
from b4519e_source import setup, part, design, SPLITS
from b4519e_motion import motion, RATE
from b4519e_meter import cells, features, NBINS
from b4519e_policy import decisions, region, allow, risks, continuous
from b4519e_score import weights, contrast, cost, J, S
from b4519e_live import Observer, replay, MODEL


class Shift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.value = model()
        cls.spec = setup()[2]['Joint']

    def test_design(self):
        all_ids = []
        for k in SPLITS:
            m = design(k)
            all_ids.extend(m['seed'])
            keep = m['keep']
            same(keep.reshape(-1, 40).sum(1), 36)
            same((keep & m['common']).reshape(-1, 40).sum(1), 18)
            self.assertEqual((keep & m['degraded']).sum(), keep.sum()//2)
        self.assertEqual(len(set(all_ids)), 480)
        self.assertFalse(part('test', 1, 'D0')['short'].any())
        self.assertTrue(part('test', 3, 'F1')['short'].all())
        with self.assertRaises(AssertionError):
            part('test', 0, 'R')

    def test_motion(self):
        t = np.linspace(0., 2., 2001)
        for u in np.linspace(.8, 1.1, 11):
            for short in (0, 1):
                common, split = motion(t, 'F', short, u, .85, 15)
                self.assertAlmostEqual(common[-1], .983*.85)
                self.assertAlmostEqual(split[-1], np.pi/2)
                for k in 'DNKRS':
                    a, b = motion(t, k, short, u, .85, 15)
                    self.assertAlmostEqual(a[-1], .983*u)
                    self.assertAlmostEqual(b[-1], np.pi/2)
                    self.assertTrue((np.abs(np.diff(a+b)) <= RATE/1000+1.e-13).all())
                    if k == 'K':
                        np.testing.assert_allclose(a[365:386], split[365:386], atol=1.e-14)
                    if k == 'N':
                        z = 2*np.pi*(u-.8)/.3
                        self.assertAlmostEqual(a[375], .278*(1.52+.12*np.sin(z))+
                                               .080*(1.39-.15*np.cos(z)))

    def test_photometric_box(self):
        a = np.zeros((3, 2, 8))
        b = a.copy()
        b[..., 0] = [[.50, .56], [.65, .68], [.20, .20]]
        optical = dict(still=[0.]*7, moving=[0.]*8)
        z, x = features(b[..., 0], np.ones(3), a, b, np.ones(3), optical)
        same(z, True)
        same(x[:, 0], np.round([30000, (.68-.358*RATE)*1.e6, (.358*.72-.20)*1.e6]))
        same(x[:, 3], np.round([0, (.65-.358*RATE)*1.e6, 0]))
        _, y = features(b[..., 0], np.ones(3), a[:, ::-1], b[:, ::-1], -np.ones(3), optical)
        same(x, y)
        with self.assertRaises(ValueError):
            features(b[..., 0], np.ones(3), a, b, np.zeros(3), optical)

    def test_thresholds(self):
        v = np.array([[3999, 6000, 120000, 0], [4000, 6000, 120000, 0],
                      [4000, 6000, 120001, 0], [36000, 35000, 120000, 8000]])
        same(region(v, 4, 6), [False, True, False, True])
        f = cells(v)
        self.assertEqual(f[1]-f[0], 32)
        self.assertEqual(f[3], NBINS-1)

    def test_table(self):
        m = self.value
        self.assertEqual(m, MODEL)
        self.assertEqual(m['per_motion'], 240*512)
        self.assertEqual(m['dev_per_motion'], 80*512)
        v = np.asarray(m['events'])
        p = risks(m)
        self.assertTrue((p.sum(-1) < 1.).all())
        for k in (1, 2):
            np.testing.assert_allclose(p[:, k-1], (v[0, :, 1:]+v[k, :, 1:])/
                                       (20.*(v[0, :, :1]+v[k, :, :1]+2)))
        self.assertFalse((allow(m, 4) & ~allow(m, 1)).any())

    def test_strict_tie(self):
        events = np.zeros((3, NBINS, 3), int)
        events[:, 1] = [1, 10, 10]
        events[1, 2] = [1, 20, 0]
        m = dict(events=events)
        same(allow(m, 1)[:3], [[0, 0, 0], [0, 0, 0], [1, 0, 1]])
        same(risks(m)[0], 0.)

    def test_policy(self):
        a = np.zeros((2, 2, 8))
        b = a.copy()
        b[..., 0] = [[.51, .51], [-.52, .60]]
        acts, z, _, _ = decisions(b[..., 0], np.ones(2), a, b, np.ones(2),
                                   self.spec, self.value)
        same(z, [True, False])
        same(acts[1], 0)
        same(continuous(b[..., 0])[0], [True, True])
        self.assertEqual(list(inspect.signature(decisions).parameters),
                         ['turn', 'speed', 'entry', 'current', 'polarity', 'optical', 'model'])
        with self.assertRaises(ValueError):
            replay({'label':1}, 0)
        with self.assertRaises(ValueError):
            Observer(None, 'truth')

    def test_weights(self):
        g = design('test')
        for label, div, count in [('Macro', 3, 294912), ('FK', 1, 294912),
                                  ('Unique', 1, 589824), ('Standard', 3, 147456),
                                  ('Long', 3, 147456), ('D', 1, 147456)]:
            keep, w, d = weights(g, label)
            self.assertEqual(div, d)
            self.assertEqual(keep.sum()*512*w.sum(), div*count)
        same(cost(np.array([[0, 1], [1, 0], [1, 1], [0, 0]], bool)), [1, 19, 20, 0])

    def test_paired(self):
        values = np.ones((144, len(CLOCKS), len(HEADS)), int)
        obs = dict(score=values, seed=np.arange(144), n=294912, div=3)
        for k, verdict in enumerate(['better', 'unresolved', 'worse']):
            values[:, S, J] = k
            row = contrast(2, 'I', 'Joint', 'Macro', obs)
            self.assertEqual(row['verdict'], verdict)
            self.assertEqual(row['net'], (1-k)*144)
            self.assertEqual(row['low'], row['high'])
            self.assertEqual(row['p'], 1. if k == 1 else math.ldexp(1., -143))


if __name__ == '__main__':
    unittest.main()
