"""Check exported single-history scheduling, shape barriers and caller isolation."""
import unittest
import numpy as np
from b4515j_runtime import ROOT, read_demo
import b4515j_export as export


class SingleHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=read_demo()
        with np.load(ROOT/'prefix.npz') as f:
            cls.data=dict(f)

    def no(self,**kw):
        with self.assertRaises((ValueError,TypeError)):
            self.m.decide(**{**self.data,**kw})

    def test_export_is_current(self):
        self.assertEqual(export.export(),(ROOT/'sampler.py').read_text('utf8').encode())
        example=export.sample()
        self.assertEqual(set(example),set(self.data))
        for k in example:
            np.testing.assert_array_equal(example[k],self.data[k])

    def test_published_example(self):
        y=self.m.decide(**self.data)
        self.assertEqual(y['clock'],'A')
        self.assertEqual(y['supplements_s'],[.375,.75,1.25])
        self.assertAlmostEqual(y['score'],-.6604086727866985,places=10)
        self.assertLess(y['score'],y['threshold'])

    def test_four_policies_and_immutable_inputs(self):
        before={k:x.copy() for k,x in self.data.items()}
        z=self.m.features(**self.data)
        self.assertEqual(z.shape,(16,))
        for k,(v,cut) in self.m.MODELS.items():
            y=self.m.decide(**self.data,policy=k)
            self.assertAlmostEqual(y['score'],np.dot(z,v),places=13)
            self.assertEqual(y['clock'],'A' if y['score']<cut else 'B')
            self.assertEqual(len(y['supplements_s']),3)
        for k,a in before.items():
            np.testing.assert_array_equal(a,self.data[k])

    def test_incompatible_camera_buffer(self):
        x=self.data['gray']
        for a in (x[:4],x[:,0],np.concatenate([x,x[4:]]),x.astype(float),np.zeros_like(x)):
            self.no(gray=a)
        z=x.copy()
        z[4,0]=0
        self.no(gray=z)

    def test_invalid_metadata(self):
        self.no(times=self.data['times'][::-1])
        self.no(polarity=np.array([1,1,-1,-1,0]))
        self.no(width=np.full(5,.1))
        self.no(width=np.full(5,np.nan))
        self.no(hom=np.ones((2,3,3)))
        self.no(hom=np.full((2,3,3),np.nan))

    def test_no_side_channel(self):
        self.no(policy='oracle')
        self.no(truth=0)
        self.no(condition='F')
        self.no(group=0)


if __name__=='__main__':
    unittest.main()
