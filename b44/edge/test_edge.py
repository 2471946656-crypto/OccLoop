"""Smoke tests that need no training code, simulator or torch."""
import sys
import unittest
import numpy as np
from occ_edge import OccLoop, ROOT, extract_centers
from occ_stream import OccLoopStream
from occ_axis import OccLoopAxis, only_dp


class Edge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(ROOT/'sample.npz',allow_pickle=False) as f:
            cls.frames = f['frames']
            cls.hom = f['hom']
        cls.model = OccLoop()

    def test_demo(self):
        result = self.model.frames(self.frames,self.hom)
        self.assertTrue(result['valid'])
        self.assertEqual(result['exit_to_entry'],[3,1,2])
        self.assertAlmostEqual(sum(result['weights'].values()),1.)
        self.assertAlmostEqual(sum(result['distribution']),1.)
        self.assertEqual(len(result['weights']),16)
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('mujoco',sys.modules)

    def test_anonymous_and_batch(self):
        c = extract_centers(self.frames,self.hom)
        d = c.copy()
        d[10] = c[10,[2,1,0]]
        d[11] = c[11,[2,0,1]]
        result = self.model.batch(np.stack([c,d]))
        np.testing.assert_array_equal(result['class_id'],[4,4])
        np.testing.assert_allclose(result['prob'][0],result['prob'][1],atol=3.e-6)

    def test_physical(self):
        model = OccLoop('physical')
        self.assertFalse(model.layers)
        p = model.frames(self.frames,self.hom)
        self.assertTrue(p['valid'])
        self.assertAlmostEqual(sum(p['weights'].values()),1.)
        self.assertEqual(p['policy'],'physical')

    def test_stream_invalid_and_reset(self):
        for method in ('memory','forget_2'):
            m = OccLoopStream(policy=method)
            first = m.frames(self.frames,self.hom)
            self.assertEqual(first['exit_to_entry'],[3,1,2])
            self.assertFalse(m.predict(np.full((12,3,2),np.nan))['valid'])
            second = m.frames(self.frames,self.hom)
            self.assertNotEqual(first['weights'],second['weights'])
            m.reset()
            self.assertEqual(first,m.frames(self.frames,self.hom))
            self.assertEqual(second,m.frames(self.frames,self.hom))
            self.assertEqual(len(second['weights']),16)
            self.assertAlmostEqual(sum(second['weights'].values()),1.)
            self.assertAlmostEqual(sum(second['distribution']),1.)

    def test_lane_isolation(self):
        rng = np.random.default_rng(31)
        for method in ('memory','forget_2'):
            alone = OccLoopStream(1,method)
            pair = OccLoopStream(2,method)
            for i in range(30):
                z = rng.normal(size=(2,6,16))
                ok = np.array([i%9!=0,i%2!=0])
                a = alone.step_scores(z[:1],ok[:1])
                b = pair.step_scores(z,ok)
                for k in a:
                    np.testing.assert_allclose(a[k],b[k][:1],atol=1.e-6,equal_nan=True)

    def test_stream_shape_and_nonfinite(self):
        c = extract_centers(self.frames,self.hom)
        model = OccLoopStream(2)
        with self.assertRaises(ValueError):
            model.predict(c)
        with self.assertRaises(ValueError):
            model.step(c)
        before = [v.copy() for v in (model.quick,model.slow,model.warm)]
        out = model.step_scores(np.full((2,6,16),np.inf),[True,True])
        np.testing.assert_array_equal(out['class_id'],[-1,-1])
        for expected,actual in zip(before,(model.quick,model.slow,model.warm)):
            np.testing.assert_array_equal(expected,actual)
        self.assertEqual(sum(v.size for v in before),321*2)
        np.testing.assert_array_equal(model.step(np.stack([c,c]))['class_id'],[4,4])

    def test_axis_and_baseline(self):
        m = OccLoopAxis()
        c = extract_centers(self.frames,self.hom)
        d = m.predict(c)
        self.assertEqual(only_dp(c)['class_id'],d['initial_class'])
        self.assertEqual(d['exit_to_entry'],[3,1,2])
        self.assertEqual(len(d['votes']),17)
        self.assertIn(d['class_id'],d['votes'].values())
        self.assertEqual(d['changed'],any(a['gain']>0 for a in d['alternatives']))
        for a in d['alternatives']:
            self.assertAlmostEqual(a['rescue']+a['harm']+a['both_wrong'],1.,places=6)
        state = m.state.copy()
        self.assertFalse(m.predict(c*np.nan)['valid'])
        np.testing.assert_array_equal(state,m.state)
        m.reset()
        self.assertEqual(m.frames(self.frames,self.hom),d)

    def test_axis_lanes(self):
        a,b = OccLoopAxis(),OccLoopAxis(2)
        rng = np.random.default_rng(6)
        for i in range(33):
            z = rng.normal(size=(2,6,17))
            m = rng.normal(size=(2,16))
            ok = np.array([i%5!=3,i%4!=2])
            x = a.step_scores(z[:1],m[:1],ok[:1])
            y = b.step_scores(z,m,ok)
            for k in x:
                np.testing.assert_allclose(x[k],y[k][:1],atol=1.e-6,equal_nan=True)

    def test_missing(self):
        blank = np.zeros_like(self.frames)
        missing = self.model.frames(blank,self.hom)
        self.assertFalse(missing['valid'])
        self.assertEqual(missing['class_id'],-1)
        with self.assertRaises(ValueError):
            self.model.frames(self.frames[:-1],self.hom)
        with self.assertRaises(ValueError):
            self.model.frames(self.frames,np.zeros_like(self.hom))
        with self.assertRaises(ValueError):
            self.model.predict(np.ones((15,3,2)))


if __name__=='__main__':
    unittest.main()
