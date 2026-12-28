"""Smoke tests that need no training code, simulator or torch."""
import sys
import unittest
import numpy as np
from occ_edge import OccLoop, ROOT, extract_centers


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
